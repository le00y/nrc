"""按 sources.lock.json 补齐缺少的上游文件。仅下载，不执行，也不覆盖修改。"""

import argparse
import hashlib
import json
import os
import subprocess
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPException
from pathlib import Path
from urllib.parse import quote
from urllib.request import ProxyHandler, build_opener

ROOT = Path(__file__).resolve().parent
LOCK = json.loads((ROOT / "sources.lock.json").read_text(encoding="utf-8"))


def blob_id(data):
    """Git blob 的对象名，中间的空字节也是对象头的一部分。"""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def publish(path, data, oid):
    if blob_id(data) != oid:
        raise ValueError(f"校验失败：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


def download(repo, name, path, oid, fallback):
    rev = LOCK[repo]["commit"]
    url = f"https://raw.githubusercontent.com/{repo}/{rev}/{quote(name)}"
    for proxy in dict.fromkeys((None, fallback)):
        opener = build_opener(ProxyHandler({"https": proxy})) if proxy else build_opener()
        try:
            with opener.open(url, timeout=15) as response:
                data = response.read()
            if blob_id(data) != oid:
                raise ValueError(f"校验失败：{url}")
            return data
        except (OSError, ValueError, HTTPException) as exc:
            error = exc
    raise RuntimeError(f"{url}：{error}")


def via_git(repo, items, proxy):
    """按仓库取回缺少的对象。cat-file 输出原始字节，不受检出换行转换影响。"""
    cache = ROOT / ".cache" / (repo.split("/")[1] + ".git")
    cache.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://github.com/{repo}.git"

    def git(*args):
        result = subprocess.run(["git", *args], capture_output=True, timeout=150,
                                env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if result.returncode:
            raise RuntimeError(result.stderr.decode(errors="replace").strip())
        return result.stdout

    if not (cache / "HEAD").is_file():
        git("init", "--bare", str(cache))
    prefix = ["--git-dir", str(cache), "-c", f"remote.origin.url={url}",
              "-c", "remote.origin.promisor=true", "-c", "remote.origin.partialclonefilter=blob:none"]
    if proxy:
        prefix.extend(["-c", f"http.proxy={proxy}"])
    # GitHub 支持按需获取对象。一次请求带走一组文件，避免逐文件建立连接。
    try:
        git(*prefix, "fetch", "--no-tags", "--no-write-fetch-head", "--filter=blob:none",
            "origin", *sorted(set(oid for _, oid in items)))
    except RuntimeError:
        # 不允许直接请求 blob 的服务器：取锁定的树，再由部分克隆按需取回文件。
        git(*prefix, "fetch", "--no-tags", "--depth=1", "--filter=blob:none",
            "origin", LOCK[repo]["commit"])
    for path, oid in items:
        data = git(*prefix, "cat-file", "blob", oid)
        if path.exists() and blob_id(path.read_bytes()) == oid:
            continue
        publish(path, data, oid)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="只做离线校验")
    parser.add_argument("--only", nargs="+", help="只处理指定目录，如 micrograd warp")
    parser.add_argument("--proxy", default=os.getenv("NRC_PROXY"), help="失败时重试的代理")
    parser.add_argument("--git-only", action="store_true", help="缺少的文件直接从 Git 取回")
    args = parser.parse_args()
    names = {r.split("/")[1] for r in LOCK}
    if args.only and not set(args.only) <= names:
        parser.error("可用目录：" + " ".join(sorted(names)))
    total = new = failed = 0
    missing = defaultdict(list)
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = []
        for repo, info in LOCK.items():
            folder = repo.split("/")[1]
            if args.only and folder not in args.only:
                continue
            for name, oid in info["files"].items():
                total += 1
                path = ROOT / "sources" / folder / name
                if path.exists():
                    if not path.is_file() or blob_id(path.read_bytes()) != oid:
                        print(f"与上游不同，已保留本地文件：{path}")
                        failed += 1
                elif args.check:
                    print(f"缺少：{path}")
                    failed += 1
                elif args.git_only:
                    missing[repo].append((path, oid))
                else:
                    job = pool.submit(download, repo, name, path, oid, args.proxy)
                    jobs.append((repo, path, oid, job))
        for repo, path, oid, job in jobs:
            try:
                publish(path, job.result(), oid)
                new += 1
            except RuntimeError:
                missing[repo].append((path, oid))
            except (OSError, ValueError) as error:
                print(error)
                failed += 1
    for repo, items in missing.items():
        print(f"Git：{repo}，{len(items)} 个文件")
        for proxy in dict.fromkeys((None, args.proxy)):
            try:
                via_git(repo, items, proxy)
                break
            except (OSError, RuntimeError, ValueError, subprocess.TimeoutExpired) as exc:
                error_text = str(exc)
        else:
            print(f"{repo}：{error_text}")
        count = sum(path.is_file() and blob_id(path.read_bytes()) == oid for path, oid in items)
        new += count
        failed += len(items) - count
    print(f"共 {total} 个文件，新增 {new}，通过 {total-failed}，失败 {failed}。")
    raise SystemExit(int(failed > 0))


if __name__ == "__main__":
    main()
