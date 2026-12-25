import argparse
import json
import os
import random
import string

import numpy as np
from tqdm import tqdm

from critic_labels import format_critic_rationale
from data_utils import *


rationale_system_prompt = "The following are given documents.\n\n{reference}"
rationale_user_prompt = "\nPlease identify documents that are useful to answer the given question: '{question}', and explain how the contents lead to the answer.\n\n"
rationale_output_prompt = "{rationale}"

critic_rationale_system_prompt = (
    "Read the following documents relevant to the given question: {query}"
    "\n{text}"
)
critic_rationale_user_prompt = (
    "\nHere is the given weak rationale: {rationale}"
    "\nPlease identify the weaknesses and hallucinations of the rationale, and give constructive criticism for improving the weak rationale."
    "\nBegin your critique with exactly [Good] if the rationale is correct and supported, or [Bad] if it is incorrect or unsupported."
)
critic_rationale_output_prompt = (
    "The critique for the rationale is: {critique}"
    "\n\nThe better rationale should be: {gold_rationale}"
)

critic_rationale_dpo_system_prompt = (
    "Read the following documents relevant to the given question: {query}"
    "\n{text}"
)
critic_rationale_dpo_user_prompt = (
    "\nHere is the given weak rationale: {rationale}"
    "\nPlease identify the weaknesses and hallucinations of the rationale, and give constructive criticism for improving the weak rationale."
)
critic_rationale_dpo_chosen_prompt = "The critique for the rationale is: {critique_accept}"
critic_rationale_dpo_rejected_prompt = "{critique_reject}"


def _normalize_answer(value):
    value = value.lower()
    value = value.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(value.split())


def rationale_supports_answer(answers, rationale):
    normalized_rationale = _normalize_answer(rationale)
    return any(_normalize_answer(answer) in normalized_rationale for answer in answers)


def run_rationale(args):
    q_lists, psgs_lists, rationale_lists = [], [], []
    for dataset_name in args.dataset_name:
        q_list, psgs_list, a_list, rationale_list, class_label = load_data_with_passage(args.input_path, dataset_name)
        q_lists.extend(q_list)
        psgs_lists.extend(psgs_list)

        rationale_list = []
        if args.do_answer:
            input_path = f"{args.input_path}/{dataset_name}/train_rationale_2k_14b.json"
        else:
            input_path = f"{args.input_path}/{dataset_name}/train_rationale_no_answer_2k_8b.json"
        with open(input_path) as fr:
            for line in fr:
                rationale_list.append(json.loads(line)["rationale"])
        rationale_lists.extend(rationale_list)

    train_data = []
    for q, pos_psgs, rationale in tqdm(zip(q_lists, psgs_lists, rationale_lists)):
        input_params = {"question": q, "reference": pos_psgs, "rationale": rationale}
        train_data.append({
            "instruction": rationale_system_prompt.format(**input_params),
            "input": rationale_user_prompt.format(**input_params),
            "output": rationale_output_prompt.format(**input_params),
        })

    random.shuffle(train_data)
    output_path = f"{args.output_file}/{args.type}_2k_14b.json"
    with open(output_path, "w") as fw:
        json.dump(train_data, fw, indent=2)


def run_critic_rationale(args):
    q_lists, a_lists, psgs_lists = [], [], []
    rationale_lists, critique_rationale_lists, gold_rationale_lists = [], [], []
    is_corrects = []

    for dataset_name in args.dataset_name:
        q_list, psgs_list, a_list, _, _ = load_data_with_passage(args.input_path, dataset_name)
        q_lists.extend(q_list)
        psgs_lists.extend(psgs_list)
        a_lists.extend(a_list)

        rationale_file = (
            "train_rationale_2k_05b.json"
            if args.do_answer
            else "train_rationale_no_answer_2k_05b.json"
        )
        with open(f"{args.input_path}/{dataset_name}/{rationale_file}") as fr:
            rationale_lists.extend(json.loads(line)["rationale"] for line in fr)

        critique_file = f"train_{args.type}_2k_3b_contrast05b_nolabel_gold.json"
        with open(f"{args.input_path}/{dataset_name}/{critique_file}") as fr:
            critique_rationale_lists.extend(json.loads(line)["critiques"] for line in fr)

        with open(f"{args.input_path}/{dataset_name}/train_rationale_2k_3b.json") as fr:
            gold_rationale_lists.extend(json.loads(line)["rationale"] for line in fr)

        is_corrects.extend(
            np.load(f"{args.input_path}/{dataset_name}/train_rationale_2k_05b_correct.npy")
        )

    train_data = []
    records = zip(
        q_lists,
        a_lists,
        psgs_lists,
        rationale_lists,
        critique_rationale_lists,
        gold_rationale_lists,
        is_corrects,
    )
    for q, a, pos_psgs, rationale, critique, gold_rationale, is_correct in tqdm(records):
        labeled_critique = format_critic_rationale(critique, bool(is_correct))
        input_params = {
            "query": q,
            "text": pos_psgs,
            "rationale": rationale,
            "gold": a if args.do_answer else "",
            "critique": labeled_critique,
            "gold_rationale": gold_rationale,
        }
        train_data.append({
            "instruction": critic_rationale_system_prompt.format(**input_params),
            "input": critic_rationale_user_prompt.format(**input_params),
            "output": critic_rationale_output_prompt.format(**input_params),
        })

    random.shuffle(train_data)
    output_path = f"{args.output_file}/{args.type}_2k_3b_contrast05b_nolabel_gold.json"
    with open(output_path, "w") as fw:
        json.dump(train_data, fw, indent=2)


def run_critic_rationale_dpo(args):
    q_lists, a_lists, psgs_lists = [], [], []
    rationale_lists = []
    rejects, accepts, gold_rationales = [], [], []

    for dataset_name in args.dataset_name:
        q_list, psgs_list, a_list, _, _ = load_data_with_passage(args.input_path, dataset_name)
        q_lists.extend(q_list)
        psgs_lists.extend(psgs_list)
        a_lists.extend(a_list)

        rationale_file = (
            "train_rationale_2k_8b.json"
            if args.do_answer
            else "train_rationale_no_answer_2k_8b.json"
        )
        with open(f"{args.input_path}/{dataset_name}/{rationale_file}") as fr:
            rationale_lists.extend(json.loads(line)["rationale"] for line in fr)

        with open(f"{args.input_path}/{dataset_name}/train_critic_rationale_2k_8b_distill8b_nolabel.json") as fr:
            rejects.extend(json.loads(line)["critiques"] for line in fr)

        with open(f"{args.input_path}/{dataset_name}/train_critic_rationale_2k_8b_distill72b_nolabel_gold.json") as fr:
            accepts.extend(json.loads(line)["critiques"] for line in fr)

        with open(f"{args.input_path}/{dataset_name}/train_rationale_2k_72b.json") as fr:
            gold_rationales.extend(json.loads(line)["rationale"] for line in fr)

    train_data = []
    records = zip(q_lists, a_lists, psgs_lists, rationale_lists, rejects, accepts, gold_rationales)
    for q, a, pos_psgs, rationale, critique_reject, critique_accept, gold_rationale in tqdm(records):
        input_params = {
            "query": q,
            "text": pos_psgs,
            "rationale": rationale,
            "gold": a if args.do_answer else "",
            "critique_reject": critique_reject,
            "critique_accept": critique_accept,
            "gold_rationale": gold_rationale,
        }
        train_data.append({
            "instruction": critic_rationale_dpo_system_prompt.format(**input_params),
            "input": critic_rationale_dpo_user_prompt.format(**input_params),
            "chosen": critic_rationale_dpo_chosen_prompt.format(**input_params),
            "rejected": critic_rationale_dpo_rejected_prompt.format(**input_params),
        })

    random.shuffle(train_data)
    output_path = f"{args.output_file}/{args.type}_2k_8b_distill72b_nolabel_dpo_gold.json"
    with open(output_path, "w") as fw:
        json.dump(train_data, fw, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--input_path", type=str, default="../data/e5/train/")
    parser.add_argument("--output_file", type=str, default="data/rbft.json")
    parser.add_argument("--position", type=str, default="random", choices=["random", "top", "bottom"])
    parser.add_argument("--topk", type=int, default=5)
    parser.add_argument("--type", type=str, default="critic")
    parser.add_argument("--dataset_name", type=str)
    parser.add_argument("--do_answer", type=str, default=True)
    parser.add_argument("--filter_type", type=str, default="90")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    args.do_answer = "no_answer" not in args.type
    args.dataset_name = args.dataset_name.split(",")

    if args.type in ("critic_rationale", "critic_rationale_no_answer"):
        run_critic_rationale(args)
    elif args.type in ("rationale", "rationale_no_answer"):
        run_rationale(args)
    elif args.type == "critic_rationale_dpo":
        run_critic_rationale_dpo(args)
    else:
        raise NotImplementedError(args.type)
