"""
Rebuild every retrieval artifact from the raw policy documents.

Pipeline (mirrors notebooks 01 and 02 exactly so chunk IDs and
vector IDs stay identical to the artifacts used in the experiments):

    data/policies/*.txt
        -> section-based chunks      (data/processed/policy_chunks.json)
        -> MiniLM embeddings         (artifacts/policy_embeddings.npy)
        -> FAISS IndexFlatIP         (artifacts/policy_index.faiss)
        -> vector metadata           (artifacts/policy_metadata.json)
        -> TF-IDF keyword artifact   (artifacts/tfidf_retrieval.joblib)

Usage:
    python -m src.build_index
"""

import re

import faiss
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer

from src import config
from src.build_tfidf import build_tfidf


# A top-level section heading such as "2. LOAN ELIGIBILITY".
# [ \t]+ (not \s+) so that a number followed by a newline is ignored.
SECTION_PATTERN = r"^(\d+)\.[ \t]+(.+)$"


def get_device():
    """Return the best available torch device name."""

    if torch.cuda.is_available():
        return "cuda"

    if torch.backends.mps.is_available():
        return "mps"

    return "cpu"


def load_policies(policy_dir=None):
    """
    Load policy text files in sorted (deterministic) order.

    Returns
    -------
    dict
        policy_name (file stem) -> full document text.
    """

    policy_dir = policy_dir or config.POLICY_DIR

    policies = {}

    for file in sorted(policy_dir.glob("*.txt")):
        policies[file.stem] = file.read_text(encoding="utf-8")

    if not policies:
        raise FileNotFoundError(
            f"No policy documents found in {policy_dir}"
        )

    return policies


def extract_policy_metadata(policy_name, content):
    """Extract title, version, effective date and authority (NB01 §4)."""

    lines = content.splitlines()

    version = re.search(r"Version\s+([\d.]+)", content)

    effective_date = re.search(r"Effective:\s*([\w-]+)", content)

    authority = re.search(r"Issuing Authority:\s*(.+)", content)

    return {
        "Policy_Name": policy_name,
        "Title": lines[0].strip(),
        "Version": version.group(1) if version else None,
        "Effective_Date": (
            effective_date.group(1) if effective_date else None
        ),
        "Issuing_Authority": (
            authority.group(1).strip() if authority else None
        ),
    }


def chunk_policy(policy_name, content):
    """
    Split one policy into top-level section chunks (NB01 §5).

    Each chunk spans from one section heading to the next, so
    numbered subsections (e.g. 2.2) stay with their parent section.
    """

    matches = list(
        re.finditer(SECTION_PATTERN, content, flags=re.MULTILINE)
    )

    if not matches:
        raise ValueError(f"No sections found in {policy_name}")

    chunks = []

    for position, match in enumerate(matches):

        start = match.start()

        end = (
            matches[position + 1].start()
            if position + 1 < len(matches)
            else len(content)
        )

        chunk_text = content[start:end].strip()

        section_number = match.group(1)

        chunks.append({
            "Chunk_ID": f"{policy_name}_s{section_number}",
            "Policy_Name": policy_name,
            "Section_Number": section_number,
            "Section_Heading": match.group(2).strip(),
            "Chunk_Text": chunk_text,
            "Word_Count": len(chunk_text.split()),
            "Character_Count": len(chunk_text),
        })

    return chunks


def build_chunks(policies):
    """Chunk every policy and attach document-level metadata."""

    all_chunks = []

    metadata_rows = []

    for policy_name, content in policies.items():
        all_chunks.extend(chunk_policy(policy_name, content))
        metadata_rows.append(
            extract_policy_metadata(policy_name, content)
        )

    chunks_df = pd.DataFrame(all_chunks).merge(
        pd.DataFrame(metadata_rows),
        on="Policy_Name",
        how="left",
        validate="many_to_one",
    )

    if chunks_df["Chunk_ID"].duplicated().any():
        raise ValueError("Duplicate chunk IDs detected")

    if chunks_df["Chunk_Text"].str.strip().eq("").any():
        raise ValueError("Empty policy chunk detected")

    return chunks_df


def embed_chunks(chunks_df, embedding_model):
    """
    Add Embedding_Text / Token_Count and return normalized embeddings.

    Embedding text = document title + newline + chunk text (NB02 §1).
    """

    chunks_df = chunks_df.reset_index(drop=True).copy()

    chunks_df["Embedding_Text"] = (
        chunks_df["Title"] + "\n" + chunks_df["Chunk_Text"]
    )

    tokenizer = embedding_model.tokenizer

    chunks_df["Token_Count"] = chunks_df["Embedding_Text"].apply(
        lambda text: len(
            tokenizer(
                text, truncation=False, add_special_tokens=True
            )["input_ids"]
        )
    )

    embeddings = embedding_model.encode(
        chunks_df["Embedding_Text"].tolist(),
        batch_size=config.BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.ascontiguousarray(embeddings, dtype=np.float32)

    return chunks_df, embeddings


def build_faiss_index(embeddings):
    """Create an exact inner-product (cosine) FAISS index."""

    index = faiss.IndexFlatIP(embeddings.shape[1])

    index.add(embeddings)

    return index


def save_artifacts(chunks_df, index_metadata, embeddings, index):
    """Persist chunks, embeddings, FAISS index and metadata."""

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # pandas.to_json is used (as in the notebooks) so the files
    # are byte-compatible with the originals.
    chunks_df.to_json(
        config.CHUNKS_PATH, orient="records", indent=4,
        force_ascii=False,
    )

    np.save(config.EMBEDDINGS_PATH, embeddings)

    faiss.write_index(index, str(config.INDEX_PATH))

    index_metadata.to_json(
        config.METADATA_PATH, orient="records", indent=4,
        force_ascii=False,
    )


def build_index():
    """Run the full rebuild and return a short summary dict."""

    policies = load_policies()

    chunks_df = build_chunks(policies)

    embedding_model = SentenceTransformer(
        config.EMBEDDING_MODEL, device=get_device()
    )

    index_metadata, embeddings = embed_chunks(chunks_df, embedding_model)

    index = build_faiss_index(embeddings)

    if index.ntotal != len(index_metadata):
        raise ValueError("FAISS index and metadata size mismatch")

    index_metadata["Vector_ID"] = np.arange(len(index_metadata))

    save_artifacts(chunks_df, index_metadata, embeddings, index)

    # TF-IDF is fitted from the metadata file written above.
    build_tfidf()

    summary = {
        "policies": len(policies),
        "chunks": len(chunks_df),
        "embedding_shape": embeddings.shape,
        "index_vectors": index.ntotal,
    }

    return summary


if __name__ == "__main__":

    result = build_index()

    print("Retrieval artifacts rebuilt successfully")

    for key, value in result.items():
        print(f"{key}: {value}")
