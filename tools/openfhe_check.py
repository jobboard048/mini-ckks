"""Cross-checks mini-ckks against OpenFHE on the same keys and ciphertexts.

Usage: python openfhe_check.py <path to the openfhe_interop executable>
"""
import json
import math
import random
import subprocess
import sys

import openfhe as fhe

# With a 50-bit first prime OpenFHE picks a single special prime, like mini-ckks.
LOG_N, SCALE_BITS, FIRST_BITS, DEPTH = 14, 40, 50, 3
ROTATION = -3
N, SLOTS = 1 << LOG_N, 1 << (LOG_N - 1)
failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"[{'ok' if ok else 'FAILED'}] {name}{': ' + detail if detail else ''}")


def close(name, got, expected, tolerance):
    error = max(abs(g - e) for g, e in zip(got, expected, strict=True))
    check(name, error < tolerance, f"max error {error:.1e} (tolerance {tolerance:.0e})")


def to_json(obj):
    return json.loads(fhe.Serialize(obj, fhe.JSON))


def limbs_of(poly):
    """The residue arrays of a serialized DCRTPoly."""
    return [limb["v"]["ptr_wrapper"]["data"]["v"] for limb in poly["v"]]


def ciphertext_polys(tree):
    return tree["value0"]["ptr_wrapper"]["data"]["v"]


def find_roots(tree, roots):
    """Collects {prime: 2N-th root of unity} from serialized ring parameters."""
    if isinstance(tree, dict):
        # cm = modulus, ru = root of unity. Multi-prime records use the same
        # names but hold a list in cm.
        if {"cm", "ru"} <= tree.keys() and isinstance(tree["cm"]["v"], int):
            roots[tree["cm"]["v"]] = tree["ru"]["v"]
        for value in tree.values():
            find_roots(value, roots)
    elif isinstance(tree, list) and tree and isinstance(tree[0], (dict, list)):
        for value in tree:
            find_roots(value, roots)


def key_digits(key):
    """The (b, a) polynomials of each digit of a serialized evaluation key."""
    data = key["ptr_wrapper"]["data"]
    return list(zip(data["bk"], data["ak"], strict=True))


def lines(polys):
    return [" ".join(map(str, limb)) for poly in polys for limb in limbs_of(poly)]


def key_lines(key):
    return lines(poly for digit in key_digits(key) for poly in digit)


def ciphertext_lines(ciphertext):
    polys = ciphertext_polys(to_json(ciphertext))
    return [f"{len(polys)} {len(polys[0]['v'])}"] + lines(polys)


def overwrite(polys, words):
    """Replaces the residues of serialized polynomials by the given ones."""
    residues = iter(map(int, words))
    for poly in polys:
        for limb in poly["v"]:
            limb["v"]["ptr_wrapper"]["data"]["v"] = [next(residues) for _ in range(N)]
    if next(residues, None) is not None:
        sys.exit("the C++ side printed too many residues")


def main(tool):
    params = fhe.CCParamsCKKSRNS()
    params.SetMultiplicativeDepth(DEPTH)
    params.SetScalingModSize(SCALE_BITS)
    params.SetFirstModSize(FIRST_BITS)
    params.SetRingDim(N)
    params.SetSecurityLevel(fhe.HEStd_128_classic)
    params.SetScalingTechnique(fhe.FIXEDMANUAL)
    params.SetKeySwitchTechnique(fhe.HYBRID)
    params.SetNumLargeDigits(DEPTH + 1)  # one prime per digit
    cc = fhe.GenCryptoContext(params)
    for feature in (fhe.PKE, fhe.KEYSWITCH, fhe.LEVELEDSHE):
        cc.Enable(feature)
    keys = cc.KeyGen()
    cc.EvalMultKeyGen(keys.secretKey)
    cc.EvalRotateKeyGen(keys.secretKey, [ROTATION])

    rng = random.Random(7)
    x = [rng.uniform(-1, 1) for _ in range(SLOTS)]
    y = [rng.uniform(-1, 1) for _ in range(SLOTS)]
    ct_x = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(x))
    ct_y = cc.Encrypt(keys.publicKey, cc.MakeCKKSPackedPlaintext(y))

    relin_tree = json.loads(fhe.SerializeEvalMultKeyString(fhe.JSON, ""))
    relin_key = relin_tree["value0"][0]["value"][0]
    rotation_tree = json.loads(fhe.SerializeEvalAutomorphismKeyString(fhe.JSON, ""))
    rotation_key = rotation_tree["value0"][0]["value"]["ptr_wrapper"]["data"][0]["value"]

    secret_poly = to_json(keys.secretKey)["value0"]["ptr_wrapper"]["data"]["s"]
    basis = [limb["v"]["ptr_wrapper"]["data"]["m"]["v"] for limb in key_digits(relin_key)[0][0]["v"]]
    if len(basis) != DEPTH + 2 or len(key_digits(relin_key)) != DEPTH + 1:
        sys.exit(f"OpenFHE chose another key layout: {len(basis)} primes")
    primes = basis[:-1]
    roots = {}
    find_roots(relin_tree, roots)
    scale = 2.0**SCALE_BITS
    print(f"primes: {[f'{q:#x}' for q in primes]}, special prime: {basis[-1]:#x}")

    def run(mode, payload, ct_scale=scale):
        """Calls the C++ bridge; see openfhe_interop.cpp for the input format."""
        text = [f"{LOG_N} {len(primes)} {ct_scale!r}"]
        text += [f"{q} {roots[q]}" for q in basis]
        text += lines([secret_poly]) + payload
        done = subprocess.run([tool, mode], input="\n".join(text), capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(f"openfhe_interop {mode} failed: {done.stderr}")
        return done.stdout.split()

    def our_decrypt(ciphertext, ct_scale):
        words = run("decrypt", ciphertext_lines(ciphertext), ct_scale)
        return [complex(float(a), float(b)) for a, b in zip(words[::2], words[1::2], strict=True)]

    def their_decrypt(ciphertext):
        plain = cc.Decrypt(keys.secretKey, ciphertext)
        plain.SetLength(SLOTS)
        return plain.GetRealPackedValue()

    def identical(name, mode, payload, expected):
        """These operations are deterministic, so every residue must be equal."""
        mine = list(map(int, run(mode, payload)))
        theirs = [v for poly in ciphertext_polys(to_json(expected)) for l in limbs_of(poly) for v in l]
        equal = sum(a == b for a, b in zip(mine, theirs))
        check(f"identical residues: {name}", len(mine) == len(theirs) == equal and equal > 0,
              f"{equal} of {len(theirs)}")

    # OpenFHE encrypts and computes, mini-ckks decrypts.
    close("OpenFHE encrypts, we decrypt", our_decrypt(ct_x, scale), x, 1e-6)
    product = cc.Rescale(cc.EvalMult(ct_x, ct_y))
    # OpenFHE reports the nominal scale here; the exact one is 2^80 / q_3.
    close("OpenFHE multiplies, we decrypt", our_decrypt(product, scale * scale / primes[-1]),
          [a * b for a, b in zip(x, y)], 1e-5)

    identical("multiply + rescale", "square", ciphertext_lines(ct_x),
              cc.Rescale(cc.EvalMultNoRelin(ct_x, ct_x)))

    # Key switching with OpenFHE's own keys, on all primes and one level down.
    for level, a, b in (("4 primes", ct_x, ct_y), ("3 primes", product, product)):
        identical(f"relinearize, {level}", "relinearize",
                  key_lines(relin_key) + ciphertext_lines(cc.EvalMultNoRelin(a, b)),
                  cc.EvalMult(a, b))
        identical(f"rotate by {ROTATION}, {level}", "rotate",
                  [str(ROTATION)] + key_lines(rotation_key) + ciphertext_lines(a),
                  cc.EvalRotate(a, ROTATION))

    # mini-ckks encrypts; OpenFHE decrypts and computes.
    tree = to_json(ct_x)
    overwrite(ciphertext_polys(tree), run("encrypt", [str(SLOTS), " ".join(map(repr, y))]))
    ct_ours = fhe.DeserializeCiphertextString(json.dumps(tree), fhe.JSON)
    close("we encrypt, OpenFHE decrypts", their_decrypt(ct_ours), y, 1e-6)
    mixed = cc.Rescale(cc.EvalMult(ct_x, ct_ours))
    close("OpenFHE multiplies its ciphertext by ours", their_decrypt(mixed),
          [a * b for a, b in zip(x, y)], 1e-5)
    # Both sides run the same public-key encryption, so noise sizes should agree.
    rms = [math.sqrt(sum((g - e) ** 2 for g, e in zip(got, want)) / SLOTS)
           for got, want in ((their_decrypt(ct_x), x), (their_decrypt(ct_ours), y))]
    print(f"rms noise decrypted by OpenFHE: its ciphertext {rms[0]:.2e}, ours {rms[1]:.2e}")

    # OpenFHE relinearizes with a key made by mini-ckks.
    before = ciphertext_polys(to_json(cc.EvalMult(ct_x, ct_y)))
    overwrite([poly for digit in key_digits(relin_key) for poly in digit], run("relin_key", []))
    fhe.ClearEvalMultKeys()
    fhe.DeserializeEvalMultKeyString(json.dumps(relin_tree), fhe.JSON)
    with_our_key = cc.EvalMult(ct_x, ct_y)
    check("OpenFHE is now using our key",
          limbs_of(before[1]) != limbs_of(ciphertext_polys(to_json(with_our_key))[1]))
    close("OpenFHE relinearizes with our key", their_decrypt(cc.Rescale(with_our_key)),
          [a * b for a, b in zip(x, y)], 1e-5)

    print("all cross-checks passed" if failures == 0 else f"{failures} cross-checks FAILED")
    return failures != 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
