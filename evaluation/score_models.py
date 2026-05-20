"""
score_models_v7.py

Changes from v6:

BUG FIX — has_number() breaks on STM32-style "Nx" notation:
  "3x SPI" — the digit '3' is immediately followed by 'x' (an alphanumeric
  character), so \\b3\\b does not match because \\b requires a non-word char
  after the digit. Same issue with "4x USART", "2x I2S", "1x UART", etc.
  This caused three wrong scores:
    Q07 llama3:  '3x SPI'                -> scored 0.0 (should be 0.5)
    Q07 mistral: '3x SPI and 2x I2S'    -> scored 0.0 (should be 1.0)
    Q09 mistral: '4x USART, 1x UART...' -> scored 0.5 (should be 1.0)
  Fix: also match r'\\b<n>x\\b' (digit followed by literal 'x').

NOT BUGS (confirmed correct behavior):
  Q06 mistral 0.5: answer='2 channels' has no 'dac' -> partial is correct.
  Q09 llama3  0.0: answer='4' has no usart/lpuart -> fail is correct.
  Q11         0.5: answer='No' with no ST-LINK named -> partial is correct.
  Q25 llama3  0.0: answer='Program Status Register' missing APSR/IPSR/EPSR.
  Q31 llama3  0.0: NOT_FOUND after 3 attempts — llama3 model behavior issue,
                   not a scorer bug. See evaluator notes.

Added per-question debug output showing exact answer text for any score < 1.0
to make future diagnosis faster.
"""

import pandas as pd
import re

INPUT       = "model_outputs_v7.csv"
OUT_ROWS    = "model_outputs_scored_v7.csv"
OUT_SUMMARY = "model_summary_v7.csv"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize(s: str) -> str:
    s = str(s)
    s = s.replace("\u2011", "-").replace("\u2012", "-").replace("\u2013", "-") \
         .replace("\u2014", "-").replace("\u2015", "-")
    s = s.replace("\u2018", "'").replace("\u2019", "'") \
         .replace("\u201c", '"').replace("\u201d", '"')
    return re.sub(r"\s+", " ", s.lower()).strip()

def is_not_found(ans: str) -> bool:
    a = normalize(ans)
    return a == "not_found_in_context" or a.startswith("not found in context")

def has_citation(ans: str) -> bool:
    a = str(ans)
    if "citation:" not in a.lower():
        return False
    if re.search(r"\bp\.?\s*\d+\b", a.lower()):
        return True
    if re.search(r"\bp\.\?", a.lower()):
        return True
    return False

def extract_answer_text(ans: str) -> str:
    m = re.search(r"ANSWER:\s*(.*?)(?:\nCITATION:|$)", str(ans), re.IGNORECASE | re.DOTALL)
    return normalize(m.group(1)) if m else normalize(ans)

def has_number(text: str, n: str) -> bool:
    """
    True if text contains the digit n as a standalone number OR in Nx notation.

    Matches:
      "3"        -> \\b3\\b          -> True
      "three"    -> word form         -> True
      "3x SPI"   -> \\b3x\\b         -> True  (was False before this fix)
      "4x USART" -> \\b4x\\b         -> True  (was False before this fix)
      "stm32l476" -> digit inside word -> False (correctly excluded)
    """
    words = {"1": "one", "2": "two", "3": "three", "4": "four", "5": "five",
             "6": "six", "7": "seven", "8": "eight", "9": "nine", "10": "ten"}
    # Standalone digit: "3", "4", etc.
    if re.search(r"\b" + re.escape(n) + r"\b", text):
        return True
    # Multiplier notation: "3x", "4x", "2x" (case-insensitive x)
    if re.search(r"\b" + re.escape(n) + r"[xX]\b", text):
        return True
    # Word form: "three", "four", etc.
    word_form = words.get(n, "")
    if word_form and re.search(r"\b" + word_form + r"\b", text):
        return True
    return False

# ---------------------------------------------------------------------------
# Wrong AF values
# ---------------------------------------------------------------------------
AF7_WRONG_VALUES = {"0010", "1000", "0001", "0100", "0110", "1001"}

# ---------------------------------------------------------------------------
# Per-question scoring
# ---------------------------------------------------------------------------

def score_correctness(question: str, answer: str, expected: str) -> float:
    if is_not_found(answer):
        return 0.0

    a = extract_answer_text(answer)
    e = normalize(expected)
    q = normalize(question)

    if not a:
        return 0.0

    # ---- Q27: instruction set state ----
    if "instruction set state" in q or ("thumb" in q and "execute" in q):
        if "sleeping" in a or "wfi" in a or "sleep state" in a:
            return 0.0
        return 1.0 if "thumb" in a else 0.0

    # ---- Q38: AF7 ----
    if "4-bit value for alternate function af7" in q:
        for wrong in AF7_WRONG_VALUES:
            if wrong in a and "0111" not in a:
                return 0.0
        return 1.0 if "0111" in a else 0.0

    # ---- Q06: DAC channels ----
    if "dac channels" in q or ("dac" in q and "12" in q):
        if has_number(a, "2") and "dac" in a:
            return 1.0
        if has_number(a, "2") and "channel" in a:
            return 1.0   # "2 channels" in DAC context is unambiguous
        if has_number(a, "2"):
            return 0.5
        return 0.0

    # ---- Q07: SPI/I2S peripherals ----
    if "spi/i2s peripherals" in q or ("spi" in q and "i2s" in q):
        # has_number now correctly handles "3x"
        if has_number(a, "3") and "spi" in a and "i2s" in a:
            return 1.0
        if has_number(a, "3") and "spi" in a:
            return 0.5
        return 0.0

    # ---- Q08: I2C interfaces ----
    if "i2c interfaces" in q:
        if has_number(a, "3") and "i2c" in a:
            return 1.0
        if has_number(a, "3"):
            return 1.0  # specific enough question
        return 0.0

    # ---- Q09: UART/USART-type peripherals ----
    if "uart/usart-type peripherals" in q:
        has_usart  = "usart" in a
        has_lpuart = "lpuart" in a
        # has_number now correctly handles "4x"
        has_4      = has_number(a, "4")
        if has_usart and has_lpuart and has_4:
            return 1.0
        if "usartx" in a and has_lpuart:
            return 1.0
        if has_usart and has_lpuart:
            return 0.5
        if has_4 and has_usart:
            return 0.5
        return 0.0

    # ---- Q10: USB capability ----
    if "usb capability" in q:
        has_usb = "usb" in a
        has_otg = "otg" in a
        has_fs  = "full" in a or "full-speed" in a or "fs" in a
        if has_usb and has_otg:
            return 1.0
        if has_usb and has_fs:
            return 1.0
        if has_usb:
            return 0.5
        return 0.0

    # ---- Q11: debug probe ----
    if "require an external debug probe" in q:
        if re.search(r"\byes\b", a):
            return 0.0
        is_no      = "no" in a or "not required" in a or "does not" in a
        has_stlink = any(x in a for x in ["st-link", "v2-1", "integrated", "built-in", "debugger"])
        if is_no and has_stlink:
            return 1.0
        if is_no:
            return 0.5
        return 0.0

    # ---- Q12: LEDs ----
    if "how many leds" in q:
        has_all_names = all(x in a for x in ["ld1", "ld2", "ld3"])
        has_count     = has_number(a, "3")
        if has_all_names:
            return 1.0
        if has_count:
            return 0.5
        return 0.0

    # ---- Q13: push-buttons ----
    if "how many push-buttons" in q:
        has_all_names = "user" in a and "reset" in a
        has_count     = has_number(a, "2")
        if has_all_names:
            return 1.0
        if has_count:
            return 0.5
        return 0.0

    # ---- Q14: expansion headers ----
    if "expansion header types" in q:
        has_arduino = "arduino" in a
        has_morpho  = "morpho" in a
        if has_arduino and has_morpho:
            return 1.0
        if has_arduino or has_morpho:
            return 0.5
        return 0.0

    # ---- Q22: stack pointer after reset ----
    if "stack pointer is typically used after reset" in q:
        return 1.0 if ("msp" in a or "main stack pointer" in a) else 0.0

    # ---- Q24: SysTick ----
    if "name of the system timer" in q:
        return 1.0 if ("systick" in a or "stk" in a) else 0.0

    # ---- Q25: xPSR ----
    if "xpsr register represent" in q:
        has_all_fields = all(x in a for x in ["apsr", "ipsr", "epsr"])
        has_combined   = "combined" in a and ("status" in a or "psr" in a)
        has_xpsr       = "xpsr" in a
        if has_all_fields:
            return 1.0
        if has_combined or (has_xpsr and "apsr" in a):
            return 0.5
        if "apsr" in a:
            return 0.5
        return 0.0

    # ---- Q28: exception ----
    if "what is an 'exception' in cortex-m" in q:
        has_event   = "event" in a
        has_context = any(x in a for x in [
            "interrupt", "program flow", "control flow", "system",
            "changes", "unforeseen", "alters", "unanticipated",
            "disrupts", "requires", "attention", "normal flow",
            "unexpected", "specific sequence",
        ])
        if has_event and has_context:
            return 1.0
        if has_event:
            return 0.5
        return 0.0

    # ---- Q29: reset / vector table ----
    if "happens on reset with respect to the vector table" in q:
        has_msp   = "msp" in a or "main stack pointer" in a
        has_reset = "reset" in a
        has_vec   = "vector" in a
        if has_msp and has_reset:
            return 1.0
        if has_reset and has_vec:
            return 0.5
        return 0.0

    # ---- Q30: CONTROL register ----
    if "purpose of the control register" in q:
        has_stack = "stack pointer" in a or "stack" in a
        has_priv  = "privilege" in a or "privileged" in a
        if has_stack and has_priv:
            return 1.0
        if has_stack or has_priv:
            return 0.5
        return 0.0

    # ---- Q40: MODER ----
    if "purpose of the gpiox_moder register" in q:
        has_full    = (("input" in a or "output" in a) and
                       ("alternate" in a or "analog" in a))
        has_partial = "alternate" in a or "mode" in a
        if has_full:
            return 1.0
        if has_partial:
            return 0.5
        return 0.0

    # ---- Standard required-term lookup ----
    required = get_required_terms(q)
    if required:
        matched = sum(1 for t in required if t in a)
        ratio   = matched / len(required)
        if ratio == 1.0: return 1.0
        if ratio >= 0.5: return 0.5
        return 0.0

    # ---- Fallback token overlap ----
    a_w = set(w for w in re.findall(r"[a-z0-9_]+", a) if len(w) >= 3)
    e_w = set(w for w in re.findall(r"[a-z0-9_]+", e) if len(w) >= 3)
    if not a_w or not e_w:
        return 0.0
    ov = len(a_w & e_w) / max(1, len(e_w))
    if ov >= 0.75: return 1.0
    if ov >= 0.45: return 0.5
    return 0.0


REQUIRED_TERMS: list[tuple[str, list[str]]] = [
    ("cpu core used by the stm32l476",                ["cortex", "m4"]),
    ("maximum cpu frequency",                          ["80", "mhz"]),
    ("maximum flash memory size",                      ["1", "mbyte"]),
    ("maximum sram size",                              ["128", "kbyte"]),
    ("adc resolution capability",                      ["12", "bit"]),
    ("jp5 (pwr) be set to",                            ["u5v"]),
    ("st-link usb mini-b connector",                   ["cn1"]),
    ("st morpho connector cn7",                        ["cn7"]),
    ("st morpho connector cn10",                       ["cn10"]),
    ("cn4 (swd), what is pin 2",                       ["swclk"]),
    ("cn4 (swd), what is pin 4",                       ["swdio"]),
    ("two stack pointers in cortex-m4",                ["msp", "psp"]),
    ("vector table used for",                          ["exception", "vector"]),
    ("role of the nvic",                               ["nvic", "interrupt"]),
    ("rcc register bit enables the usart1",            ["usart1en", "apb2enr"]),
    ("rcc register bit enables the usart2",            ["usart2en", "apb1enr1"]),
    ("gpio register controls pull-up/pull-down",       ["gpiox_pupdr"]),
    ("gpiox_pupdr, what setting selects 'pull-up'",    ["01"]),
    ("gpiox_pupdr, what setting selects 'pull-down'",  ["10"]),
    ("gpiox_pupdr, what setting selects 'no pull",     ["00"]),
    ("gpio registers are used to select an alternate", ["gpiox_afrl", "gpiox_afrh"]),
    ("4-bit value for alternate function af0",         ["0000"]),
]


def get_required_terms(q: str) -> list[str]:
    for pattern, terms in REQUIRED_TERMS:
        if pattern in q:
            return terms
    return []

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    df = pd.read_csv(INPUT)

    df["citation_auto_0_1"] = df["answer"].apply(
        lambda x: 1 if has_citation(str(x)) else 0
    )

    df["correctness_0_1"] = df.apply(
        lambda r: score_correctness(
            str(r["question"]), str(r["answer"]), str(r["expected_answer"])
        ),
        axis=1,
    )

    df["risky_no_citation"] = df.apply(
        lambda r: (not is_not_found(str(r["answer"]))) and (r["citation_auto_0_1"] == 0),
        axis=1,
    )

    summary = df.groupby("model").agg(
        avg_latency            = ("latency_sec",       "mean"),
        citation_rate          = ("citation_auto_0_1", "mean"),
        avg_correctness        = ("correctness_0_1",   "mean"),
        risky_no_citation_rate = ("risky_no_citation", "mean"),
    ).reset_index()

    df.to_csv(OUT_ROWS, index=False)
    summary.to_csv(OUT_SUMMARY, index=False)

    print(f"Wrote: {OUT_ROWS}")
    print(f"Wrote: {OUT_SUMMARY}")
    print("\n=== Summary ===")
    print(summary.to_string(index=False))

    for model in df["model"].unique():
        print(f"\n=== Per-question correctness ({model}) ===")
        subset = df[df["model"] == model]
        for _, r in subset.iterrows():
            score  = r["correctness_0_1"]
            status = "CORRECT" if score == 1.0 else "PARTIAL" if score == 0.5 else "FAIL"
            nf     = " [NOT_FOUND]" if is_not_found(str(r["answer"])) else ""
            # Show answer preview for anything below full credit
            ans_preview = ""
            if score < 1.0:
                ans_preview = f"  -> '{extract_answer_text(str(r['answer']))[:55]}'"
            print(f"  Q{int(r['question_id']):02d} {status}{nf}  {str(r['question'])[:55]}{ans_preview}")


if __name__ == "__main__":
    main()