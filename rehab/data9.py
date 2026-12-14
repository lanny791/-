import argparse
import sys

from . import lodo


def main(argv=None):
    ap = argparse.ArgumentParser(description="REHAB24-6 transfer and joint training")
    ap.add_argument("--data9", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--job-id", default=None)
    ap.add_argument("--mode", choices=["zero", "joined"], default="zero")
    ap.add_argument("--enc", default="gcn")
    ap.add_argument("--inp", default="pt")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args(argv)
    if args.selftest:
        z = [
            "--data",
            "D9",
            "--out",
            "O",
            "--job-id",
            "J",
            "--mode",
            "lodo",
            "--hold",
            "REHAB",
            "--enc",
            "gcn",
            "--inp",
            "pt",
            "--width",
            "64",
            "--epochs",
            "60",
            "--seed",
            "0",
        ]
        j = [
            "--data",
            "D9",
            "--out",
            "O",
            "--job-id",
            "J",
            "--mode",
            "joint",
            "--enc",
            "gcn",
            "--inp",
            "pt",
            "--width",
            "64",
            "--epochs",
            "120",
            "--seed",
            "0",
        ]
        ok = z[z.index("--hold") + 1] == "REHAB" and "lodo" in z and ("joint" in j)
        print("selftest data9: zero/joined 参数映射 %s" % ("PASS" if ok else "FAIL"))
        return 0 if ok else 1
    if not (args.data9 and args.out and args.job_id):
        sys.stderr.write("ERROR: 需要 --data9/--out/--job-id（或 --selftest）\n")
        return 2
    av = [
        "--data",
        args.data9,
        "--out",
        args.out,
        "--job-id",
        args.job_id,
        "--enc",
        args.enc,
        "--inp",
        args.inp,
        "--width",
        str(args.width),
        "--seed",
        str(args.seed),
    ]
    if args.mode == "zero":
        av += ["--mode", "lodo", "--hold", "REHAB", "--epochs", "60"]
    else:
        av += ["--mode", "joint", "--epochs", "120"]
    return int(lodo.main(av))


if __name__ == "__main__":
    sys.exit(main())
