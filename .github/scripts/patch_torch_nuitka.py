"""给 torch 打一个 Nuitka 兼容补丁。

背景：Nuitka 编译出来的函数不支持重新赋值 ``__code__``。torch 2.x 的
``torch/utils/_contextlib.py`` 里有个 ``_set_stack_frame_name``（用来让
装饰器在 traceback 里显示原本的函数名），import torch 时会改写
``fn.__code__``，在 Nuitka 下直接抛::

    RuntimeError: __code__ is not writable in Nuitka

结果是打包出来的程序一启动就退出，而且没有控制台，用户只看到
“双击没反应”。这里在编译前把这个函数的函数体改成直接返回（只影响
traceback 里显示的名字，不影响任何计算）。

用法：``python .github/scripts/patch_torch_nuitka.py``
退出码 0 表示补丁已就位（或本来就打好了），非 0 表示需要人工检查。
"""

import ast
import pathlib
import re
import subprocess
import sys

# Windows 的 Actions runner 控制台默认 cp1252，打印中文会 UnicodeEncodeError，
# 这里强制按 UTF-8 输出，避免补丁明明生效了却因为一句日志把构建搞挂。
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


EARLY_RETURN = (
    "    # --- nuitka-shim: Nuitka 下函数不支持改写 __code__，这里直接跳过 ---\n"
    "    return None\n"
)

FALLBACK_SHIM = '''

# --- nuitka-shim ---
# 兜底：上面的函数体替换没生效时，用同名函数覆盖它。
def _set_stack_frame_name(*args, **kwargs):
    return None
'''

PATTERN = re.compile(r"def _set_stack_frame_name\([^)]*\)[^:\n]*:\s*\n", re.S)


def patch_source(src: str):
    """返回 (新源码, 说明)。

    优先用 AST 找到函数体第一句，在它前面插一句 return（不受返回注解、
    装饰器、多行签名影响）；AST 找不到时退回正则，再退回同名函数覆盖。
    """
    if "nuitka-shim" in src:
        return src, "已经打过补丁"

    try:
        tree = ast.parse(src)
    except SyntaxError:
        tree = None

    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "_set_stack_frame_name":
                first = node.body[0]
                lines = src.splitlines(keepends=True)
                indent = " " * first.col_offset
                insert_at = first.lineno - 1
                lines.insert(insert_at, indent + "return None  # nuitka-shim\n")
                new_src = "".join(lines)
                try:
                    ast.parse(new_src)
                except SyntaxError:
                    return src + FALLBACK_SHIM, "AST 插入后语法异常，改用同名函数覆盖"
                return new_src, "已用 AST 在 %s 开头插入 return" % node.name

    match = PATTERN.search(src)
    if match:
        return src[: match.end()] + EARLY_RETURN + src[match.end():], "已在函数开头插入 return"

    return src + FALLBACK_SHIM, "没找到函数定义，改用同名函数覆盖"


def main() -> int:
    try:
        import torch
    except Exception as exc:
        print("导入 torch 失败，无法打补丁：%s: %s" % (type(exc).__name__, exc))
        return 1

    root = pathlib.Path(torch.__file__).parent
    target = root / "utils" / "_contextlib.py"
    if not target.exists():
        print("找不到 %s，torch 版本结构可能变了" % target)
        return 1

    src = target.read_text(encoding="utf-8")
    new_src, reason = patch_source(src)
    if new_src != src:
        target.write_text(new_src, encoding="utf-8")
    print("torch 补丁：%s（%s）" % (reason, target))

    # 补丁后用子进程验证一次（同一进程里 torch 无法二次导入）
    check = subprocess.run(
        [sys.executable, "-c",
         "import torch, torch.nn.utils.parametrizations; print(torch.__version__)"],
        capture_output=True, text=True, encoding="utf-8", errors="replace",
    )
    print("验证 import torch 返回码：%s" % check.returncode)
    if check.stdout.strip():
        print("torch 版本：%s" % check.stdout.strip().splitlines()[-1])
    if check.returncode != 0:
        print("验证失败，尾部输出：")
        print((check.stderr or "")[-1500:])
        return 1
    print("验证通过：import torch / torch.nn.utils.parametrizations 正常")

    # 顺手列出 torch 里其它直接改写 __code__ 的位置，方便下次排查同类问题
    hits = []
    for path in root.rglob("*.py"):
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        if "__code__ =" in text or "__code__=" in text:
            hits.append(str(path.relative_to(root)))
    if hits:
        print("提醒：以下文件仍会改写 __code__，若再次启动失败优先看它们：")
        for item in hits:
            print("  - %s" % item)
    else:
        print("没有发现其它改写 __code__ 的位置")

    print("torch 版本：%s" % getattr(sys.modules["torch"], "__version__", "unknown"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
