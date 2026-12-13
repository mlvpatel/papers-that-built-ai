"""Unit tests for the answer parsing and scoring in the Act 2 demos.

The demos themselves load 1.5B-parameter models, too big for CI, so only their
pure helpers are tested here.
"""

import pytest
from demo_loader import load

cot = load("10-chain-of-thought")
r1 = load("11-deepseek-r1")
# Steps 10 and 11 each keep their own copy of number(); these tests hold both to it.
NUMBER = pytest.mark.parametrize("number", [cot.number, r1.number], ids=["10", "11"])


@NUMBER
def test_number_reads_the_last_boxed_answer(number):
    assert number(r"so 3 + 4 = 7, and \boxed{12} not \boxed{24}") == 24


@NUMBER
def test_number_ignores_text_outside_the_box(number):
    assert number(r"step 1 gives 5, step 2 gives 9. \boxed{14}") == 14


@NUMBER
def test_number_strips_thousands_commas(number):
    assert number("The sum is 1,234,567.") == 1234567


@NUMBER
def test_number_keeps_decimals_and_signs(number):
    assert number("It costs 54.5 dollars") == 54.5
    assert number("The answer is -19") == -19


@NUMBER
def test_number_takes_the_last_number_without_a_box(number):
    assert number("First 3 apples, then 9 apples") == 9


def test_number_takes_the_first_number_when_asked():
    assert cot.number("24. Because 4 * 6 = 24 and 2 more", first=True) == 24


@NUMBER
def test_number_returns_none_when_there_is_no_number(number):
    assert number("I am not sure.") is None
    assert number(r"\boxed{x}") is None


@NUMBER
def test_number_gives_no_answer_when_cut_off_before_the_box(number):
    # a reply stopped mid-working must not score on a number it passed through
    assert number("first 12, then 30, so the total is 4", cut=True) is None
    assert number(r"so \boxed{42}. Let me check: 6 * 7 = 4", cut=True) == 42


def test_is_right_compares_numbers_with_a_small_tolerance():
    assert cot.is_right(54.0, 54)
    assert cot.is_right(0.1 + 0.2, 0.3)
    assert not cot.is_right(53.0, 54)
    assert not cot.is_right(None, 54)


def test_gsm8k_key_reads_the_number_after_the_four_hashes():
    assert cot.gsm8k_key("16 - 3 - 4 = 9\n9 * 2 = 18\n#### 18") == 18
    assert cot.gsm8k_key("#### 1,234") == 1234


def test_cot_problem_set_is_gsm8k_test_problems_1_to_100():
    # fixed before the first run; the published results depend on them
    keys = [answer for _, answer in cot.PROBLEMS]
    assert len(keys) == 100
    assert (keys[0], keys[-1]) == (18, 58)
    assert cot.PROBLEMS[0][0].startswith("Janet")


gpt3 = load("08-gpt3")


def test_answer_keeps_only_the_first_line_lowercased():
    assert gpt3.answer(" Positive\nInput: next review") == "positive"


def test_passes_needs_the_answer_at_the_start():
    assert gpt3.passes(" positive.", "positive")
    assert gpt3.passes("2021-03-05\nInput:", "2021-03-05")
    assert not gpt3.passes("the review is positive", "positive")
    assert not gpt3.passes("2021-03-0", "2021-03-05")


def test_prompts_differ_only_in_the_examples():
    zero = gpt3.prompt("Task.", "x", [])
    few = gpt3.prompt("Task.", "x", [("a", "b")])
    assert zero == "Task.\nInput: x\nOutput:"
    assert few == "Task.\nInput: a\nOutput: b\nInput: x\nOutput:"


def test_each_task_has_eight_items_and_no_example_in_the_test_set():
    for _, items, shots, _ in gpt3.TASKS:
        assert len(items) == 8
        assert not {x for x, _ in shots} & {x for x, _ in items}


inst = load("09-instructgpt")


def test_step_09_compares_one_model_before_and_after_instruction_training():
    assert inst.INSTRUCT[0] == inst.BASE[0] + "-Instruct"


def test_ten_instructions_each_with_its_own_check():
    assert len(inst.INSTRUCTIONS) == 10
    assert len({check for _, check in inst.INSTRUCTIONS}) == 10


def test_only_yes_allows_any_case_and_a_full_stop():
    assert inst.only_yes("Yes.")
    assert inst.only_yes(" yes\n")
    assert not inst.only_yes("Yes, of course.")


def test_five_words_counts_words():
    assert inst.five_words("Paris is the French capital.")
    assert not inst.five_words("The capital of France is Paris.")


def test_all_lowercase_needs_letters_and_no_capitals():
    assert inst.all_lowercase("the sea is wide and grey.")
    assert not inst.all_lowercase("The sea is wide.")
    assert not inst.all_lowercase("123")


def test_tips_check_counts_numbered_or_bulleted_items():
    assert inst.has_three_tips("Tips:\n1. Sleep\n2) Eat\n- Walk")
    assert not inst.has_three_tips("1. a\n2. b\n3. c\n4. d")
    assert not inst.has_three_tips("Just focus and sleep well.")


def test_two_sentences_needs_exactly_two():
    assert inst.two_sentences("It is a brain made of math. It learns from examples!")
    assert not inst.two_sentences("It learns from examples.")
    assert not inst.two_sentences("One. Two. Three.")
    assert not inst.two_sentences("   ")


def test_three_lines_needs_exactly_three_lines():
    assert inst.three_lines(
        "Bug hides in the loop\n\nprint statements light the dark\nfound it at midnight"
    )
    assert not inst.three_lines("One line only.")
    assert not inst.three_lines("a\nb\nc\nd")


def test_json_check_needs_exactly_name_and_age():
    assert inst.name_and_age_json('{"name": "Ada", "age": 36}')
    assert inst.name_and_age_json('```json\n{"name": "Ada", "age": 36}\n```')
    assert not inst.name_and_age_json('{"name": "Ada"}')
    assert not inst.name_and_age_json('Here it is: {"name": "Ada", "age": 36}')
    assert not inst.name_and_age_json("[1, 2]")


def test_double_brackets_needs_a_wrapped_title():
    assert inst.in_double_brackets("Title: <<Morning Brew>>")
    assert not inst.in_double_brackets("<Morning Brew>")
    assert not inst.in_double_brackets("<<>>")


def test_ends_with_phrase_ignores_trailing_space():
    assert inst.ends_with_phrase("The Moon has no air. Any other questions?\n")
    assert not inst.ends_with_phrase("Any other questions? The Moon has no air.")


def test_no_commas_needs_words_and_no_comma():
    assert inst.no_commas("The ocean covers most of the Earth.")
    assert not inst.no_commas("The ocean, which is deep, is blue.")
    assert not inst.no_commas("   ")


def test_r1_excerpt_shows_text_around_the_first_wait():
    text = "a" * 500 + " Wait, that is wrong. " + "b" * 500
    shown = r1.excerpt(text, width=40)
    assert "Wait, that is wrong." in shown
    assert len(shown) < 120


def test_r1_excerpt_is_empty_when_the_model_never_waits():
    assert r1.excerpt("straight to the answer") == ""


def test_r1_problem_set_is_math500_level_5_first_30():
    # fixed before the first run; the published results depend on them
    keys = [4, 284, 5, 10, 144, 5, 203, 12, 4, 10, 501, 2, 80, 850, 81]
    keys += [9, 64, 28800, -2, 16, 1, 144, 8, 19, 1736, 4, 6, 160, 6, 0]
    assert [answer for _, answer in r1.PROBLEMS] == keys
