# Copyright (C) 2023-2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""
Metrics for text similarity
"""

from collections.abc import Iterator
from difflib import SequenceMatcher
from transformers import AutoTokenizer
from PIL import Image
import torch
import torch.nn.functional as F

import cv2
import logging
import inspect
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer, util
from transformers import CLIPImageProcessor, CLIPModel
from tqdm import tqdm
from skimage.metrics import structural_similarity
from sklearn.metrics.pairwise import cosine_similarity

# Reduce INFO log messages printed during SentenceTransformer and CLIP initialization
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("transformers").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)


def evaluate_similarity(
    model: SentenceTransformer, data_gold: pd.DataFrame, data_prediction: pd.DataFrame
) -> tuple[dict, dict]:
    answers_gold = data_gold["answers"].values
    answers_prediction = data_prediction["answers"].values

    metric_per_chat_answer_list = []
    metric_per_question = []

    # gold, prediction are output of the model to compare
    # type: str, in question mode
    # type: list, in chat mode
    gold: list[str] | str
    prediction: list[str] | str
    for i, (gold, prediction) in tqdm(
        enumerate(zip(answers_gold, answers_prediction)),
        total=min(len(answers_gold), len(answers_prediction)),
        desc="Similarity evaluation",
    ):
        if isinstance(gold, list):
            if not isinstance(prediction, list):
                raise ValueError(
                    f"Prompt {i}: GT and prediction data are inconsistent. GT data is a list of answers, but prediction is a string."
                )
            if len(gold) != len(prediction):
                raise ValueError(f"Prompt {i}: GT and prediction data have different amount of answers.")
            input_list = [*gold, *prediction]
            n = len(gold)
        else:
            if not isinstance(prediction, str):
                raise ValueError(
                    f"Prompt {i}: GT and prediction data are inconsistent. Prediction data is a list of answers, but GT is a string."
                )
            input_list = [gold, prediction]
            n = 1

        embeddings = model.encode(input_list, convert_to_tensor=True, show_progress_bar=False)
        embeddings_gold = embeddings[:n]
        embeddings_pred = embeddings[n:]
        cos_sims = util.cos_sim(embeddings_gold, embeddings_pred).diagonal().cpu().numpy()
        metric_per_question.append(np.mean(cos_sims))
        if isinstance(gold, list):
            metric_per_chat_answer_list.append(cos_sims)

    metric_dict = {"similarity": np.mean(metric_per_question)}
    additional_info = {"similarity": metric_per_question}
    if metric_per_chat_answer_list:
        additional_info["similarity_per_chat_replicas"] = metric_per_chat_answer_list

    return metric_dict, additional_info


def evaluate_divergency(tokenizer, data_gold, data_prediction):
    answers_gold = data_gold["answers"].values
    answers_prediction = data_prediction["answers"].values

    DEBUG = False
    # NOTE: a - reference answers, b - answers to evaluate
    fdt_list = []  # each value = the position of first divergent (different) token.
    sdt_list = []  # each value = number of tokens to correct in the prediction.
    sdtn_list = []  # each value = share of tokens to correct in the prediction
    fdt_max = []  # each value = total number of tokens in the reference
    for a_answer, b_answer in zip(answers_gold, answers_prediction):
        # in chat mode - gold, prediction are list of answers
        # let's check only last answer
        if isinstance(a_answer, list):
            if not isinstance(b_answer, list):
                raise ValueError(
                    "GT and prediction data are inconsistent. GT data is a list, but prediction is a string."
                )
            if not a_answer or not b_answer:
                raise ValueError("List of answers can't be empty.")
            a_answer = a_answer[-1]
            b_answer = b_answer[-1]
        elif not isinstance(b_answer, str):
            raise ValueError("GT and prediction data are inconsistent. Prediction data is a list, but GT is a string.")
        # Without add_special_tokens=False, tokenizers that prepend BOS make every answer start
        # with the same matching token: an empty prediction then scores SDT = 0 and FDT is off by one.
        a_indexes = tokenizer.encode(a_answer, add_special_tokens=False, return_tensors="pt").squeeze().tolist()
        b_indexes = tokenizer.encode(b_answer, add_special_tokens=False, return_tensors="pt").squeeze().tolist()
        # squeeze() turns a single token into a plain int; make it a list before the
        # empty checks below, which call len() and would treat token id 0 as empty.
        if isinstance(a_indexes, int):
            a_indexes = [a_indexes]
        if isinstance(b_indexes, int):
            b_indexes = [b_indexes]
        if not a_indexes and not b_indexes:
            sdt_list.append(0)
            fdt_list.append(0)
            sdtn_list.append(0)
            fdt_max.append(0)
        elif a_indexes and not b_indexes:
            sdt_list.append(len(a_indexes))
            fdt_list.append(0)
            sdtn_list.append(1)
            fdt_max.append(len(a_indexes))
        elif not a_indexes and b_indexes:
            sdt_list.append(len(b_indexes))
            fdt_list.append(0)
            sdtn_list.append(1)
            fdt_max.append(0)
        else:
            fdt_max.append(len(a_indexes))

            # autojunk is off: for answers of 200+ tokens it skips frequent tokens such as
            # punctuation when matching, which inflates SDT and can shorten FDT.
            matcher = SequenceMatcher(None, a_indexes, b_indexes, autojunk=False)
            blocks = matcher.get_matching_blocks()
            a, b, size = blocks[0]
            fdt = 0
            if a == 0 and b == 0:
                fdt = blocks[0].size
            fdt_list.append(fdt)

            num_matched = sum(block.size for block in blocks)
            length = max(len(a_indexes), len(b_indexes))
            sdt = length - num_matched
            sdt_list.append(sdt)
            sdt_norm = sdt / length
            sdtn_list.append(sdt_norm)

            if DEBUG:
                print(blocks)
                for block in blocks:
                    a, b, size = block
                    matched = a_indexes[a : a + size + 1]
                    print(matched)
                    print(tokenizer.decode(matched))
                    matched = b_indexes[b : b + size + 1]
                    print(matched)
                    print(tokenizer.decode(matched))
    fdt_max = np.average(fdt_max)
    metric_per_question = {
        "FDT": fdt_list,
        "SDT": sdt_list,
        "FDT norm": np.array(fdt_list) / fdt_max,
        "SDT norm": sdtn_list,
    }

    fdt_avg = np.average(fdt_list)
    metric_dict = {
        "FDT": fdt_avg,
        "SDT": np.average(sdt_list),
        "FDT norm": fdt_avg / fdt_max,
        "SDT norm": np.average(sdtn_list),
    }

    return metric_dict, metric_per_question


class TextSimilarity:
    def __init__(self, model_id) -> None:
        trust_remote_code = False
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        except Exception:
            trust_remote_code = True
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

        model_kwargs = {"trust_remote_code": trust_remote_code, "device": "cpu"}
        if "tokenizer_kwargs" in inspect.signature(SentenceTransformer.__init__).parameters:
            if hasattr(tokenizer, "pad_token") and tokenizer.pad_token:
                pad_token = tokenizer.pad_token
            else:
                pad_token = tokenizer.eos_token
            model_kwargs["tokenizer_kwargs"] = {"pad_token": pad_token}

        self.model = SentenceTransformer(model_id, **model_kwargs)

    def evaluate(self, gt, prediction):
        return evaluate_similarity(self.model, gt, prediction)


class TextDivergency:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer

    def evaluate(self, gt, prediction):
        return evaluate_divergency(self.tokenizer, gt, prediction)


class TranscriptSimilarity:
    """Corpus and per-sample similarity between reference and hypothesis transcriptions."""

    def __init__(self, language: str = "") -> None:
        self._character_level = language.strip().lower() in {"zh", "ja", "chinese", "japanese"}

    def _similarity(self, reference, hypothesis):
        from jiwer import cer, wer

        error_rate = cer(reference, hypothesis) if self._character_level else wer(reference, hypothesis)
        return max(0.0, 1.0 - float(error_rate))

    def evaluate(self, gt, prediction):
        from .utils import normalize_text

        references = [normalize_text(str(x)) for x in gt["answers"].values]
        hypotheses = [normalize_text(str(x)) for x in prediction["answers"].values]

        per_prompt = [
            self._similarity(reference, hypothesis)
            for reference, hypothesis in tqdm(
                zip(references, hypotheses), total=len(references), desc="Similarity evaluation"
            )
        ]
        return {"similarity": self._similarity(references, hypotheses)}, {"similarity": per_prompt}


class KLDivergency:
    # ~0 	        distributions are almost identical
    # 0.001 – 0.05	minor differences
    # 0.05 – 0.5	noticeable differences in predictions
    # > 1           significantly different distributions

    def _calculate_kl_per_token(self, gold_logits: torch.Tensor, prediction_logits: torch.Tensor) -> torch.Tensor:
        # formula from llama-perplexity tool
        gold_logits = gold_logits.to(dtype=torch.float64)
        prediction_logits = prediction_logits.to(dtype=torch.float64)

        gold_log_probs = torch.log_softmax(gold_logits, dim=-1)
        prediction_log_probs = torch.log_softmax(prediction_logits, dim=-1)
        valid_mask = torch.isfinite(gold_log_probs)

        gold_probs = torch.exp(gold_log_probs)
        kl_terms = torch.where(
            valid_mask,
            gold_probs * (gold_log_probs - prediction_log_probs),
            torch.zeros_like(gold_probs),
        )
        return kl_terms.sum(dim=-1)

    def evaluate(self, gts, predictions):
        logits_gold = gts["logits_path"].values
        logits_prediction = predictions["logits_path"].values

        metric_per_question = {
            "kl_divergency": [],
            "kl_divergency_p99": [],
            "kl_divergency_p95": [],
            "kl_divergency_p10": [],
            "kl_divergency_min": [],
            "kl_divergency_max": [],
        }
        all_kl_values = []

        for gold_path, prediction_path in tqdm(
            zip(logits_gold, logits_prediction),
            total=min(len(logits_gold), len(logits_prediction)),
            desc="KL divergence evaluation",
        ):
            with open(gold_path, "rb") as f:
                gold_logits = torch.from_numpy(np.load(f))

            with open(prediction_path, "rb") as f:
                prediction_logits = torch.from_numpy(np.load(f))

            if gold_logits.shape != prediction_logits.shape:
                raise ValueError(
                    f"Logit tensor shape mismatch: {gold_path} has shape {gold_logits.shape}, "
                    f"but {prediction_path} has shape {prediction_logits.shape}"
                )
            kl_per_step = self._calculate_kl_per_token(gold_logits, prediction_logits)
            kl_values = kl_per_step.detach().cpu().numpy().reshape(-1)

            metric_per_question["kl_divergency"].append(round(float(np.mean(kl_values)), 7))
            metric_per_question["kl_divergency_p99"].append(round(float(np.percentile(kl_values, 99)), 7))
            metric_per_question["kl_divergency_p95"].append(round(float(np.percentile(kl_values, 95)), 7))
            metric_per_question["kl_divergency_p10"].append(round(float(np.percentile(kl_values, 10)), 7))
            metric_per_question["kl_divergency_min"].append(round(float(np.min(kl_values)), 7))
            metric_per_question["kl_divergency_max"].append(round(float(np.max(kl_values)), 7))
            all_kl_values.append(kl_values)

        all_kl_values_np = np.concatenate(all_kl_values) if all_kl_values else np.array([], dtype=np.float32)
        metric_dict = {
            "kl_divergency": round(float(np.mean(all_kl_values_np)), 7),
            "kl_divergency_p99": round(float(np.percentile(all_kl_values_np, 99)), 7),
            "kl_divergency_p95": round(float(np.percentile(all_kl_values_np, 95)), 7),
            "kl_divergency_p10": round(float(np.percentile(all_kl_values_np, 10)), 7),
            "kl_divergency_min": round(float(np.min(all_kl_values_np)), 7),
            "kl_divergency_max": round(float(np.max(all_kl_values_np)), 7),
        }
        return metric_dict, metric_per_question


# Image metrics
def evaluate_image_similarity(processor, model, data_gold, data_prediction):
    images_gold = data_gold["images"].values
    images_prediction = data_prediction["images"].values

    metric_per_image = []
    for gold, prediction in tqdm(
        zip(images_gold, images_prediction),
        total=min(len(images_gold), len(images_prediction)),
        desc="Image Similarity evaluation",
    ):
        gold_image = Image.open(gold)
        prediction_image = Image.open(prediction)

        gold_inputs = processor(images=gold_image, return_tensors="pt")["pixel_values"]
        prediction_inputs = processor(images=prediction_image, return_tensors="pt")[
            "pixel_values"
        ]

        with torch.no_grad():
            gold_outputs = model.get_image_features(gold_inputs)
            prediction_outputs = model.get_image_features(prediction_inputs)

        # if transformers < 5.0 image features are torch.Tensor
        # if transformers >= 5.0 it is transformers.modeling_outputs.BaseModelOutputWithPooling
        # which has pooler_output and last_hidden_state attributes
        if not isinstance(gold_outputs, torch.Tensor) and hasattr(gold_outputs, "pooler_output"):
            gold_outputs = gold_outputs.pooler_output
            prediction_outputs = prediction_outputs.pooler_output
        cos_sim = F.cosine_similarity(gold_outputs, prediction_outputs)
        print("cos_sim: ", cos_sim.item())
        metric_per_image.append(cos_sim.item())

    metric_dict = {"similarity": np.mean(metric_per_image)}
    return metric_dict, {"similarity": metric_per_image}


class ImageSimilarity:
    def __init__(self, model_id) -> None:
        self.processor = CLIPImageProcessor.from_pretrained(model_id)
        self.model = CLIPModel.from_pretrained(model_id).eval()

    def evaluate(self, gt, prediction):
        return evaluate_image_similarity(self.processor, self.model, gt, prediction)


class EmbedsSimilarity:
    def evaluate(self, data_gold, data_prediction):
        embeds_gold = data_gold["embeds_path"].values
        embeds_prediction = data_prediction["embeds_path"].values

        metric_per_gen = []
        metric_per_passages = []
        for gold, prediction in tqdm(
            zip(embeds_gold, embeds_prediction),
            total=min(len(embeds_gold), len(embeds_prediction)),
            desc="Embeds Similarity evaluation",
        ):
            with open(gold, "rb") as f:
                gold_data = np.load(f)

            with open(prediction, "rb") as f:
                prediction_data = np.load(f)

            if gold_data.shape != prediction_data.shape:
                raise ValueError(
                    f"Embeds shape mismatch: {gold} has shape {gold_data.shape}, but {prediction} has shape {prediction_data.shape}"
                )

            cos_sim_all = cosine_similarity(gold_data, prediction_data)
            cos_sim = np.diag(cos_sim_all)
            metric_per_passages.append(cos_sim)
            metric_per_gen.append(np.mean(cos_sim))

        metric_dict = {"similarity": np.mean(metric_per_gen)}
        return metric_dict, {"similarity": metric_per_gen, "similarity_per_passages": metric_per_passages}


class RerankingSimilarity:
    MISSING_DOCUMENT_PENALTY = 1

    def evaluate(self, data_gold, data_prediction):
        gold_results = data_gold["top_n_scores_path"].values
        prediction_results = data_prediction["top_n_scores_path"].values

        metric_per_query = []
        similarity_per_query = []
        for gold, prediction in tqdm(
            zip(gold_results, prediction_results),
            total=min(len(gold_results), len(prediction_results)),
            desc="Reranking Similarity evaluation",
        ):
            with open(gold, "rb") as f:
                gold_data = np.load(f)

            with open(prediction, "rb") as f:
                prediction_data = np.load(f)

            prediction_scores = {int(pred_info[0]): pred_info[1] for pred_info in prediction_data}
            per_query_text = []
            for document_idx, gold_score in gold_data:
                # if documents is not presented in ranking list, let's set 1 as max possible score difference
                scores_diff = self.MISSING_DOCUMENT_PENALTY
                if document_idx in prediction_scores:
                    scores_diff = abs(gold_score - prediction_scores[document_idx])
                per_query_text.append(scores_diff.item())

            metric_per_query.append(per_query_text)
            dist = np.linalg.norm(per_query_text)
            similarity_per_query.append(1 / (1 + dist))

        metric_dict = {"similarity": np.mean(similarity_per_query)}
        return metric_dict, {"similarity": similarity_per_query, "per_text_scores_diff": metric_per_query}


class VideoSimilarity:
    """Distances between the target and the base video of each prompt, over all frames of both videos.

    similarity  Cosine similarity of ViViT (google/vivit-b-16x2) embeddings, averaged over views. A view is what
                ViViT takes: 32 consecutive frames of 224x224. The views are the fewest 32-frame clips that cover
                all frames, times the fewest 224x224 crops that cover the whole frame after its shorter side is
                resized to 224, so the frame edges are scored too. Clips and crops are spread evenly, so
                neighbours overlap when the frame count or the resized longer side is not a multiple of 32 or
                224. On 32m + 1 frames, the last frame is left out (see window_starts). Videos of fewer than
                32 frames are stretched to 32 by repeating frames.
    SSIM        Of every frame pair, in grayscale, averaged over the frames.
    LPIPS       Of every frame pair (AlexNet), averaged over the frames.
    tLPIPS      LPIPS between the frame-to-frame differences of the two videos, i.e. of their motion, averaged
                over all pairs of consecutive frames.
    """

    def __init__(self) -> None:
        from transformers import VivitImageProcessor, VivitModel

        self.embeds_model = "google/vivit-b-16x2"
        self.embeds_model_frame_num = 32
        self.processor = VivitImageProcessor.from_pretrained(self.embeds_model)
        self.model = VivitModel.from_pretrained(self.embeds_model).eval()

        import lpips

        # alex - faster; vgg - more rigorous assessments; to check when collecting statistics
        self.lpips_model = lpips.LPIPS(net="alex").to("cpu")

    # The largest size of the decoded frames of a video: the metrics keep both videos in memory.
    MAX_VIDEO_BYTES = 2**30

    @staticmethod
    def load_video_frames(video_path: str, max_bytes: int = MAX_VIDEO_BYTES) -> np.ndarray:
        """All frames of a video as uint8 RGB, shape (T, H, W, 3).

        A video whose frames take more than `max_bytes` is an error rather than a reason to run out of memory. The
        frame count in the file rejects it before decoding, and the decoding stops at `max_bytes` if the count is
        wrong. Videos are not cut short: the metrics score every frame.
        """
        cap = cv2.VideoCapture(str(video_path))
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        max_frames = max_bytes // max(width * height * 3, 1)
        too_long = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) > max_frames
        frames = []
        while not too_long:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            too_long = len(frames) > max_frames
        cap.release()
        if too_long:
            raise ValueError(
                f"{video_path} has more than {max_frames} frames of {width}x{height}, the most that fit in "
                f"{max_bytes / 2**30:g} GiB. The video metrics keep every frame of both videos in memory and score "
                "each of them: compare shorter videos."
            )
        if not frames:
            raise ValueError(f"No frames decoded from {video_path}")
        return np.stack(frames)

    @staticmethod
    def window_starts(length: int, window: int, drop_single_leftover: bool = False) -> list[int]:
        """Starts of the fewest windows of size `window` that cover `length`, spread evenly over it.

        With `drop_single_leftover`, used for frames only, a single last frame left over by whole windows is
        dropped rather than given a window of its own: LTX videos have 8k + 1 frames, and 32m + 1 frames take m
        clips without overlap before the last frame, while covering it too would need m + 1 clips that share 31
        frames. For LTX, the last frame is one of the 8 frames of the last latent frame, and the other 7 stay in
        view. Rows and columns are always covered, so a difference at the frame edge is scored.
        """
        if drop_single_leftover and length > window and length % window == 1:
            length -= 1
        count = -(-length // window)
        return np.linspace(0, length - window, count).round().astype(int).tolist()

    def get_vivit_views(self, video: np.ndarray) -> Iterator[torch.Tensor]:
        """ViViT inputs that together cover all frames and the whole frame, each of shape (32, 3, 224, 224).

        Each clip is preprocessed when its views are needed: the float32 pixels of a whole video would take several
        times the memory of its frames.
        """
        clip = self.embeds_model_frame_num
        if len(video) < clip:
            video = video[np.linspace(0, len(video) - 1, clip).astype(int)]
        crop_height, crop_width = self.processor.crop_size["height"], self.processor.crop_size["width"]
        for start in self.window_starts(len(video), clip, drop_single_leftover=True):
            # The default preprocessing resizes the shorter side to 256 and keeps the 224x224 center: on a 16:9 video
            # that drops half of the width. Resizing the shorter side to the crop size and tiling the longer one
            # keeps it.
            pixels = self.processor(
                list(video[start : start + clip]),
                size={"shortest_edge": max(crop_height, crop_width)},
                do_center_crop=False,
                return_tensors="pt",
            )["pixel_values"][0]
            _, _, height, width = pixels.shape
            for top in self.window_starts(height, crop_height):
                for left in self.window_starts(width, crop_width):
                    yield pixels[:, :, top : top + crop_height, left : left + crop_width]

    @torch.no_grad()
    def get_embedding(self, gold_video: np.ndarray, predicted_video: np.ndarray) -> float:
        """Cosine similarity of the ViViT embeddings of the same view of both videos, averaged over the views."""
        similarities = []
        for gold, predicted in zip(self.get_vivit_views(gold_video), self.get_vivit_views(predicted_video)):
            embeddings = self.model(pixel_values=torch.stack([gold, predicted])).last_hidden_state[:, 0, :]
            similarities.append(F.cosine_similarity(embeddings[:1], embeddings[1:]).item())
        return float(np.mean(similarities))

    def convert_frame_to_lpips_tensor(self, frame: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(frame).float().permute(2, 0, 1) / 255.0
        # [0, 1] -> [-1, 1]
        tensor = tensor * 2 - 1
        return tensor.unsqueeze(0)

    @torch.no_grad()
    def get_lpips(self, gold_video: np.ndarray, pred_video: np.ndarray) -> float:
        lpips_scores = []
        for gold_frame, pred_frame in zip(gold_video, pred_video):
            gold_tensor = self.convert_frame_to_lpips_tensor(gold_frame)
            pred_tensor = self.convert_frame_to_lpips_tensor(pred_frame)
            lpips_scores.append(self.lpips_model(gold_tensor, pred_tensor).item())
        return float(np.mean(lpips_scores))

    @staticmethod
    def max_frame_difference(video: np.ndarray) -> int:
        """Largest absolute change of a pixel value between two consecutive frames."""
        return max(
            int(np.abs(video[i + 1].astype(np.int16) - video[i].astype(np.int16)).max()) for i in range(len(video) - 1)
        )

    @staticmethod
    def get_frame_difference_for_tlpips(video: np.ndarray, index: int, max_diff: int) -> torch.Tensor:
        """Difference between frames `index` + 1 and `index`, shape (1, 3, H, W), divided by the largest difference
        in the video so that it is in [-1, 1] as LPIPS expects. Built one pair at a time: the differences of a whole
        video are float32 and would take four times the memory of its frames."""
        diff = torch.from_numpy(video[index + 1].astype(np.float32) - video[index].astype(np.float32))
        # if no changes occurred, max_diff will be 0; no normalization is required
        if max_diff != 0:
            diff = diff / max_diff
        return diff.permute(2, 0, 1).unsqueeze(0)

    @torch.no_grad()
    def get_temporal_lpips(self, gold_video: np.ndarray, pred_video: np.ndarray) -> float:
        """
        Temporal LPIPS: compares MOTION (frame differences) between videos
        """
        if len(gold_video) < 2:
            return float("nan")
        gold_max_diff = self.max_frame_difference(gold_video)
        pred_max_diff = self.max_frame_difference(pred_video)

        temporal_lpips_scores = []
        for i in range(len(gold_video) - 1):
            gold_tensor = self.get_frame_difference_for_tlpips(gold_video, i, gold_max_diff)
            pred_tensor = self.get_frame_difference_for_tlpips(pred_video, i, pred_max_diff)
            temporal_lpips_scores.append(self.lpips_model(gold_tensor, pred_tensor).item())
        return float(np.mean(temporal_lpips_scores))

    def get_ssim(self, gold_video: np.ndarray, pred_video: np.ndarray) -> list[float]:
        ssim_vals = []
        for gold_frame, pred_frame in zip(gold_video, pred_video):
            gf_gray = cv2.cvtColor(gold_frame, cv2.COLOR_RGB2GRAY)
            pf_gray = cv2.cvtColor(pred_frame, cv2.COLOR_RGB2GRAY)
            ssim_vals.append(structural_similarity(gf_gray, pf_gray))
        return ssim_vals

    @staticmethod
    def match_frames(gold: str, prediction: str, gold_video: np.ndarray, predicted_video: np.ndarray):
        """The two videos cut to their common frames; videos of different frame sizes cannot be compared."""
        if gold_video.shape[1:] != predicted_video.shape[1:]:
            raise ValueError(
                f"Videos of different frame sizes cannot be compared: {gold} is "
                f"{gold_video.shape[2]}x{gold_video.shape[1]}, {prediction} is "
                f"{predicted_video.shape[2]}x{predicted_video.shape[1]}. Generate both with the same width and height."
            )
        if len(gold_video) != len(predicted_video):
            frames = min(len(gold_video), len(predicted_video))
            logger.warning(
                f"{gold} has {len(gold_video)} frames and {prediction} has {len(predicted_video)}: "
                f"only the first {frames} are compared. Generate both with the same number of frames."
            )
            gold_video, predicted_video = gold_video[:frames], predicted_video[:frames]
        return gold_video, predicted_video

    def evaluate(self, data_gold, data_prediction):
        videos_gold = data_gold["videos"].values
        videos_prediction = data_prediction["videos"].values

        metric_per_video = []
        ssim_per_video = []
        lpips_per_video = []
        tlpips_per_video = []
        for gold, prediction in tqdm(zip(videos_gold, videos_prediction), desc="Video Similarity evaluation"):
            gold_video, predicted_video = self.match_frames(
                gold, prediction, self.load_video_frames(str(gold)), self.load_video_frames(str(prediction))
            )

            cos_sim_mean = self.get_embedding(gold_video, predicted_video)

            ssim_vals = self.get_ssim(gold_video, predicted_video)
            ssim_avg = sum(ssim_vals) / len(ssim_vals)

            lpips = self.get_lpips(gold_video, predicted_video)
            tlpips = self.get_temporal_lpips(gold_video, predicted_video)

            metric_per_video.append(cos_sim_mean)
            ssim_per_video.append(ssim_avg)
            lpips_per_video.append(lpips)
            tlpips_per_video.append(tlpips)

        metric_dict = {"similarity": np.mean(metric_per_video)}
        return metric_dict, {
            "similarity": metric_per_video,
            "SSIM (higher is better, 1.0 best)": ssim_per_video,
            "LPIPS (lower is better, 0 best)": lpips_per_video,
            "tLPIPS (lower is better, 0 best)": tlpips_per_video,
        }
