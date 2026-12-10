# Ramanujan Basic Problem Generator - 1000 Problems
import json
import random
random.seed(42)
def generate_dataset(num_problems: int = 1000) -> list[dict[str, str]]:
    records: list[dict[str, str]] = []; seen_problems: set[str] = set(); generators = [gen_linear_equation, gen_arithmetic_progression, gen_modular_arithmetic, gen_combinations, gen_boolean_logic, gen_syllogism_deduction]; idx = 0
    while len(records) < num_problems:
        fn = generators[idx % len(generators)]; idx += 1; problem, solution = fn()
        if problem not in seen_problems: seen_problems.add(problem); records.append({"problem": problem, "solution": solution})
    return records
def gen_linear_equation() -> tuple[str, str]:
    x = random.randint(-25, 25); a = random.choice([i for i in range(-12, 13) if i not in (-1, 0, 1)]); b = random.randint(-40, 40); c = a * x + b; sign = "+" if b >= 0 else "-"; problem = f"Solve for x: {a}x {sign} {abs(b)} = {c}"
    solution = (
        f"Subtract {b} from both sides: {a}x = {c - b}. "
        f"Divide by {a}: x = {x}."
    )
    return problem, solution
def gen_arithmetic_progression() -> tuple[str, str]:
    a1 = random.randint(1, 30); d = random.randint(2, 12); n = random.randint(8, 25); nth_term = a1 + (n - 1) * d; total_sum = n * (a1 + nth_term) // 2
    problem = (
        f"An arithmetic sequence starts at {a1} with common difference {d}. "
        f"Find the sum of the first {n} terms."
    )
    solution = (
        f"Term {n} is {a1} + ({n} - 1)*{d} = {nth_term}. "
        f"Sum is {n}*({a1} + {nth_term})/2 = {total_sum}."
    )
    return problem, solution
def gen_modular_arithmetic() -> tuple[str, str]: base = random.randint(2, 11); exp = random.randint(2, 6); mod = random.randint(3, 13); val = pow(base, exp); rem = val % mod; problem = f"Compute ({base}^{exp}) mod {mod}."; solution = f"{base}^{exp} = {val}. Dividing {val} by {mod} leaves remainder {rem}."; return problem, solution
def gen_combinations() -> tuple[str, str]: n = random.randint(5, 14); k = random.randint(2, n - 1); import math; ans = math.comb(n, k); problem = f"How many ways can {k} items be chosen from {n} distinct items without replacement or order?"; solution = f"C({n}, {k}) = {n}! / ({k}! * ({n}-{k})!) = {ans}."; return problem, solution
def gen_boolean_logic() -> tuple[str, str]:
    p = random.choice([True, False]); q = random.choice([True, False]); r = random.choice([True, False]); imp = (not p) or q; disj = (not q) or r; res = imp and disj
    problem = (
        f"Given P = {p}, Q = {q}, and R = {r}, evaluate: "
        f"((P -> Q) AND ((NOT Q) OR R))."
    )
    solution = (
        f"P -> Q is {imp}. (NOT Q) OR R is {disj}. "
        f"{imp} AND {disj} evaluates to {res}."
    )
    return problem, solution
def gen_syllogism_deduction() -> tuple[str, str]:
    templates = [
        ("All primes greater than 2 are odd. {n} is a prime greater than 2. Is {n} odd? Answer True or False.", "True. By the premise, every prime greater than 2 is odd; {n} satisfies both conditions.",),
        ("If an integer is divisible by 12, then it is divisible by 4. Integer X is divisible by 12. Must X be divisible by 4? Answer True or False.", "True. By modus ponens, divisibility by 12 implies divisibility by 4.",),
        ("If an integer is divisible by 4, then it is divisible by 2. Integer Y is divisible by 2. Must Y be divisible by 4? Answer True or False.", "False. Divisibility by 2 does not imply divisibility by 4 (counterexample: 6 is divisible by 2, not 4).",),
    ]
    t_idx = random.randrange(len(templates))
    if t_idx == 0: n = random.choice([3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]); return templates[0][0].format(n=n), templates[0][1].format(n=n)
    return templates[t_idx]
def format_as_sample_text(records: list[dict[str, str]] = generate_dataset()) -> str: blocks = [f"Problem: {row['problem']}\nSolution: {row['solution']}" for row in records]; return "\n\n".join(blocks)
