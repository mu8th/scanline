"""The parser: tokens to a syntax tree.

Recursive descent for declarations and statements, precedence climbing for
expressions. The grammar, informally:

    program   := (function | uniform | constant)*
    function  := "fn" NAME "(" [NAME ":" TYPE {"," NAME ":" TYPE}] ")" "->" TYPE block
    uniform   := "param" NAME ":" TYPE "=" expr ["in" expr ".." expr] ";"
    constant  := "const" NAME [":" TYPE] "=" expr ";"
    block     := "{" statement* [expr] "}"
    statement := ("let" | "var") NAME [":" TYPE] "=" expr ";"
               | target ("=" | "+=" | "-=" | "*=" | "/=") expr ";"
               | "while" expr block
               | "for" NAME "in" expr ".." expr block
               | "if" expr block ["else" (block | if)]
               | "break" ";"
               | "return" expr ";"            (only as a block's last statement)

A block's value is its last expression, written without a semicolon, as in
Rust. ``return e;`` in last position means the same thing. There is no early
return: every function has one exit, which is what lets the compiler keep the
whole program in structured form all the way to WebAssembly.
"""

from __future__ import annotations

from . import ast
from .lexer import Token, tokenize
from .source import CompileError, Source, Span

# Binary operators by binding strength, loosest first.
PRECEDENCE: dict[str, int] = {
    "||": 1,
    "&&": 2,
    "|": 3,
    "^": 4,
    "&": 5,
    "==": 6, "!=": 6,
    "<": 7, "<=": 7, ">": 7, ">=": 7,
    "<<": 8, ">>": 8, ">>>": 8,
    "+": 9, "-": 9,
    "*": 10, "/": 10,
}
ASSIGN_OPS = ("=", "+=", "-=", "*=", "/=")

#: Deepest nesting of parentheses, calls and blocks. Keeps the recursive parser
#: (and every recursive pass after it) inside Python's stack on hostile input.
MAX_DEPTH = 64


class Parser:
    def __init__(self, source: Source) -> None:
        self.source = source
        self.tokens = tokenize(source)
        self.pos = 0
        self.depth = 0

    # ── Token helpers ────────────────────────────────────────────────────

    @property
    def tok(self) -> Token:
        return self.tokens[self.pos]

    def at(self, *kinds: str) -> bool:
        return self.tok.kind in kinds

    def advance(self) -> Token:
        token = self.tok
        if token.kind != "eof":
            self.pos += 1
        return token

    def accept(self, kind: str) -> Token | None:
        if self.tok.kind == kind:
            return self.advance()
        return None

    def expect(self, kind: str, what: str | None = None, hint: str | None = None) -> Token:
        if self.tok.kind == kind:
            return self.advance()
        found = "the end of the program" if self.tok.kind == "eof" else f"`{self.tok.text}`"
        raise CompileError(f"expected {what or f'`{kind}`'}, found {found}", self.tok.span, hint)

    def enter(self) -> None:
        self.depth += 1
        if self.depth > MAX_DEPTH:
            raise CompileError(f"this is nested more than {MAX_DEPTH} levels deep", self.tok.span,
                               "split the expression into `let` bindings")

    def leave(self) -> None:
        self.depth -= 1

    # ── Declarations ─────────────────────────────────────────────────────

    def program(self) -> ast.Program:
        program = ast.Program()
        while not self.at("eof"):
            if self.at("fn"):
                program.functions.append(self.function())
            elif self.at("param"):
                program.uniforms.append(self.uniform())
            elif self.at("const"):
                program.consts.append(self.constant())
            else:
                raise CompileError(
                    f"expected `fn`, `param` or `const`, found `{self.tok.text}`", self.tok.span,
                    "statements live inside functions",
                )
        return program

    def type_name(self) -> str:
        return self.expect("ident", "a type", "types are f32, i32, bool, vec2 and vec3").text

    def function(self) -> ast.FnDecl:
        start = self.expect("fn").span
        name = self.expect("ident", "a function name")
        self.expect("(")
        params: list[ast.ParamDecl] = []
        while not self.at(")"):
            pname = self.expect("ident", "a parameter name")
            self.expect(":", hint=f"every parameter needs a type: `{pname.text}: f32`")
            ptype = self.type_name()
            params.append(ast.ParamDecl(pname.text, ptype, pname.span))
            if not self.accept(","):
                break
        self.expect(")")
        self.expect("->", hint="every function returns a value: `-> f32`")
        ret = self.type_name()
        body = self.block()
        return ast.FnDecl(name.text, params, ret, body, start.to(body.span), name.span)

    def uniform(self) -> ast.UniformDecl:
        start = self.expect("param").span
        name = self.expect("ident", "a parameter name")
        self.expect(":", hint=f"`param {name.text}: f32 = 1.0 in 0.0..2.0;`")
        type_name = self.type_name()
        self.expect("=", hint="a param needs a default value")
        default = self.expression()
        lo = hi = None
        if self.accept("in"):
            lo = self.expression()
            self.expect("..", hint="a range is written `lo..hi`")
            hi = self.expression()
        end = self.expect(";")
        return ast.UniformDecl(name.text, type_name, default, lo, hi, start.to(end.span), name.span)

    def constant(self) -> ast.ConstDecl:
        start = self.expect("const").span
        name = self.expect("ident", "a constant name")
        declared = self.type_name() if self.accept(":") else None
        self.expect("=")
        value = self.expression()
        end = self.expect(";")
        return ast.ConstDecl(name.text, declared, value, start.to(end.span), name.span)

    # ── Statements ───────────────────────────────────────────────────────

    def block(self) -> ast.Block:
        self.enter()
        open_brace = self.expect("{")
        stmts: list[ast.Stmt] = []
        tail: ast.Expr | None = None
        while not self.at("}"):
            if self.at("eof"):
                raise CompileError("this `{` is never closed", open_brace.span)
            if self.at("let", "var"):
                stmts.append(self.let())
            elif self.at("while"):
                stmts.append(self.while_())
            elif self.at("for"):
                stmts.append(self.for_())
            elif self.at("break"):
                token = self.advance()
                self.expect(";")
                stmts.append(ast.Break(token.span))
            elif self.at("return"):
                token = self.advance()
                tail = self.expression()
                self.expect(";")
                if not self.at("}"):
                    raise CompileError(
                        "`return` is only allowed as the last statement of a function",
                        token.span,
                        "ScanLine has no early return; use `if`/`else` and let the last "
                        "expression be the result",
                    )
            elif self.at("if"):
                node = self.if_()
                if self.at("}"):
                    tail = node  # the checker decides whether it is a value or a statement
                else:
                    self.accept(";")
                    stmts.append(ast.ExprStmt(node.span, node))
            else:
                expr = self.expression()
                if self.at(*ASSIGN_OPS):
                    op = self.advance().text
                    value = self.expression()
                    end = self.expect(";")
                    stmts.append(ast.Assign(expr.span.to(end.span), expr, op, value))
                elif self.at("}"):
                    tail = expr
                elif self.at("eof"):
                    raise CompileError("this `{` is never closed", open_brace.span)
                else:
                    hint = ("an expression on its own does nothing; assign it, or drop the "
                            "`;` if it is the block's value")
                    if self.at(";"):
                        raise CompileError("this expression's value is never used", expr.span, hint)
                    self.expect(";", hint=hint)
        close = self.advance()
        self.leave()
        return ast.Block(open_brace.span.to(close.span), stmts, tail)

    def let(self) -> ast.Let:
        keyword = self.advance()
        name = self.expect("ident", "a variable name")
        declared = self.type_name() if self.accept(":") else None
        self.expect("=", hint=f"`{keyword.text} {name.text} = ...;` — every variable starts "
                              "with a value")
        init = self.expression()
        end = self.expect(";")
        return ast.Let(keyword.span.to(end.span), name.text, declared, init,
                       keyword.kind == "var", name.span)

    def while_(self) -> ast.While:
        keyword = self.advance()
        cond = self.expression()
        body = self.block()
        return ast.While(keyword.span.to(body.span), cond, body)

    def for_(self) -> ast.For:
        keyword = self.advance()
        var = self.expect("ident", "a loop variable")
        self.expect("in", hint="`for i in 0..8 { ... }`")
        lo = self.expression()
        self.expect("..", hint="`for i in 0..8 { ... }`")
        hi = self.expression()
        body = self.block()
        return ast.For(keyword.span.to(body.span), var.text, lo, hi, body, var.span)

    def if_(self) -> ast.If:
        keyword = self.expect("if")
        cond = self.expression()
        then = self.block()
        els: ast.Block | None = None
        if self.accept("else"):
            if self.at("if"):
                nested = self.if_()
                els = ast.Block(nested.span, [], nested)
            else:
                els = self.block()
        return ast.If(keyword.span.to((els or then).span), cond, then, els)

    # ── Expressions ──────────────────────────────────────────────────────

    def expression(self, min_prec: int = 1) -> ast.Expr:
        self.enter()
        left = self.unary()
        while True:
            op = self.tok.kind
            prec = PRECEDENCE.get(op)
            if prec is None or prec < min_prec:
                break
            self.advance()
            right = self.expression(prec + 1)
            left = ast.Binary(left.span.to(right.span), op, left, right)
        if self.at("%"):
            raise CompileError("`%` is not an operator in ScanLine", self.tok.span,
                               "use mod(a, b) for floats, or `&` with a mask for integers")
        self.leave()
        return left

    def unary(self) -> ast.Expr:
        if self.at("-", "!", "~"):
            op = self.advance()
            self.enter()
            operand = self.unary()
            self.leave()
            # Fold the sign into a literal so `-2147483648` and `-1.5` are literals.
            if op.kind == "-" and isinstance(operand, ast.IntLit):
                value = ((-operand.value + 0x8000_0000) & 0xFFFF_FFFF) - 0x8000_0000
                return ast.IntLit(op.span.to(operand.span), value)
            if op.kind == "-" and isinstance(operand, ast.FloatLit):
                return ast.FloatLit(op.span.to(operand.span), -operand.value)
            return ast.Unary(op.span.to(operand.span), op.kind, operand)
        return self.postfix()

    def postfix(self) -> ast.Expr:
        expr = self.primary()
        while self.at("."):
            self.advance()
            name = self.expect("ident", "a component such as `x` or `xy`")
            expr = ast.Field(expr.span.to(name.span), expr, name.text)
        return expr

    def primary(self) -> ast.Expr:
        token = self.tok
        if token.kind == "int":
            self.advance()
            return ast.IntLit(token.span, int(token.value))  # type: ignore[arg-type]
        if token.kind == "float":
            self.advance()
            return ast.FloatLit(token.span, float(token.value))  # type: ignore[arg-type]
        if token.kind in ("true", "false"):
            self.advance()
            return ast.BoolLit(token.span, token.kind == "true")
        if token.kind == "ident":
            self.advance()
            if self.at("("):
                self.advance()
                args: list[ast.Expr] = []
                while not self.at(")"):
                    args.append(self.expression())
                    if not self.accept(","):
                        break
                close = self.expect(")", hint="a call's arguments are separated by commas")
                return ast.Call(token.span.to(close.span), token.text, args, token.span)
            return ast.Name(token.span, token.text)
        if token.kind == "(":
            self.advance()
            inner = self.expression()
            self.expect(")")
            return inner
        if token.kind == "if":
            return self.if_()
        found = "the end of the program" if token.kind == "eof" else f"`{token.text}`"
        raise CompileError(f"expected an expression, found {found}", token.span)


def parse(source: Source) -> ast.Program:
    """Parse a whole program."""
    return Parser(source).program()


def span_text(source: Source, span: Span) -> str:
    return source.text[span.start:span.end]
