"""
Banking AI policy retrieval module.

Loads retrieval artifacts and provides semantic,
keyword and hybrid policy retrieval functionality.
"""

import joblib

from sklearn.metrics.pairwise import cosine_similarity

from src.fusion import reciprocal_rank_fusion
import json

import faiss
import numpy as np
import pandas as pd
import torch

from sentence_transformers import SentenceTransformer

from src import config

class BankingRetriever:

    """
    Retrieval system for banking policy documents.
    """

    
    def __init__(self, device=None):


        # Model configuration
        self.model_name = config.EMBEDDING_MODEL

        self.device = device or self._get_device()

        # Artifact paths
        self.index_path = config.INDEX_PATH

        self.metadata_path = config.METADATA_PATH

        self.tfidf_path = config.TFIDF_ARTIFACT_PATH

        # Retrieval configuration
        self.top_k = config.TOP_K

        self.candidate_k = config.CANDIDATE_K

        self.rrf_constant = config.RRF_CONSTANT

        self.semantic_weight = config.SEMANTIC_WEIGHT

        self.keyword_weight = config.KEYWORD_WEIGHT

        # Validate file availability
        self._check_artifact_files()

        # Load FAISS index
        self.index = faiss.read_index(
            str(self.index_path)
        )

        # Load policy metadata
        self.metadata = self._load_metadata()

        # Load embedding model
        self.embedding_model = SentenceTransformer(
            self.model_name,
            device=self.device
        )

        # Load TF-IDF artifact
        self._load_tfidf()

        # Validate retrieval components
        self._validate_artifacts()

        self._validate_tfidf()
    @staticmethod
    def _get_device():

        if torch.cuda.is_available():
            return "cuda"

        if torch.backends.mps.is_available():
            return "mps"

        return "cpu"
    def _check_artifact_files(self):

        required_files = [

            self.index_path,

            self.metadata_path,

            self.tfidf_path
        ]

        for file_path in required_files:

            if not file_path.is_file():

                raise FileNotFoundError(

                    f"Required retrieval artifact missing: "
                    f"{file_path}"
                )
    def _load_metadata(self):

        with open(

            self.metadata_path,

            "r",

            encoding="utf-8"

        ) as file:

            metadata = json.load(file)

        return pd.DataFrame(metadata)

    def _validate_artifacts(self):

        required_columns = {

            "Vector_ID",
            "Chunk_ID",
            "Policy_Name",
            "Section_Number",
            "Section_Heading",
            "Chunk_Text",
            "Version",
            "Effective_Date"
        }

        missing_columns = (
            required_columns
            - set(self.metadata.columns)
        )

        if missing_columns:

            raise ValueError(
                f"Missing metadata columns: {missing_columns}"
            )

        if self.index.ntotal == 0:

            raise ValueError(
                "FAISS index is empty"
            )

        if self.index.ntotal != len(self.metadata):

            raise ValueError(
                "FAISS index and metadata size mismatch"
            )

        if not self.metadata["Chunk_ID"].is_unique:

            raise ValueError(
                "Duplicate chunk IDs detected"
            )

        if not np.array_equal(

            self.metadata["Vector_ID"].to_numpy(),

            np.arange(self.index.ntotal)

        ):

            raise ValueError(
                "Vector ID alignment mismatch"
            )

        model_dimension = (
            self.embedding_model.get_embedding_dimension()
        )

        if self.index.d != model_dimension:

            raise ValueError(
                "Embedding dimension mismatch"
            )

    def get_summary(self):

        return {

            "Retrieval_Method":
                config.RETRIEVAL_METHOD,

            "Embedding_Model":
                self.model_name,

            "Device":
                self.device,

            "Total_Vectors":
                self.index.ntotal,

            "Embedding_Dimension":
                self.index.d,

            "Metadata_Records":
                len(self.metadata),

            "Unique_Policies":
                self.metadata["Policy_Name"].nunique(),

            "TFIDF_Matrix_Shape":
                self.tfidf_matrix.shape,

            "TFIDF_Vocabulary_Size":
                self.tfidf_matrix.shape[1],

            "Semantic_Weight":
                self.semantic_weight,

            "Keyword_Weight":
                self.keyword_weight,

            "Candidate_K":
                self.candidate_k,

            "RRF_Constant":
                self.rrf_constant,

            "Top_K":
                self.top_k
        }
    def _validate_query(self, query, top_k):

        if not isinstance(query, str):

            raise ValueError(
                "Query must be a string"
            )

        if not query.strip():

            raise ValueError(
                "Query cannot be empty"
            )

        if type(top_k) is not int or top_k < 1:

            raise ValueError(
                "top_k must be a positive integer"
            )
    def semantic_search(self, query, top_k=None):

        """
        Retrieve policy passages using MiniLM
        embeddings and FAISS similarity search.
        """

        if top_k is None:
            top_k = self.top_k

        self._validate_query(query, top_k)

        top_k = min(
            top_k,
            self.index.ntotal
        )

        # Generate query embedding
        query_vector = self.embedding_model.encode(

            [query],

            convert_to_numpy=True,

            normalize_embeddings=True
        )

        # Ensure FAISS-compatible vector format
        query_vector = np.ascontiguousarray(

            query_vector,

            dtype=np.float32
        )

        # Search FAISS index
        scores, indices = self.index.search(

            query_vector,

            top_k
        )

        results = []

        # Retrieve corresponding policy metadata
        for rank, (score, vector_id) in enumerate(

            zip(scores[0], indices[0]),

            start=1
        ):

            if vector_id < 0:
                continue

            document = self.metadata.iloc[vector_id]

            results.append({

                "Rank": rank,

                "Similarity_Score": float(score),

                "Vector_ID": int(vector_id),

                "Chunk_ID": document["Chunk_ID"],

                "Policy_Name": document["Policy_Name"],

                "Section_Number": document["Section_Number"],

                "Section_Heading": document["Section_Heading"],

                "Content": document["Chunk_Text"],

                "Version": document["Version"],

                "Effective_Date": document["Effective_Date"]
            })

        return results

    def keyword_search(self, query, top_k=None):

        """
        Retrieve policy passages using
        customized TF-IDF and cosine similarity.
        """

        if top_k is None:

            top_k = self.top_k

        self._validate_query(query, top_k)

        # Transform customer question
        query_vector = self.tfidf_vectorizer.transform(
            [query]
        )

        # Handle unknown vocabulary
        if query_vector.nnz == 0:

            return []

        # Calculate cosine similarity
        scores = cosine_similarity(

            query_vector,

            self.tfidf_matrix

        )[0]

        # Rank policy passages
        ranked_indices = np.argsort(

            -scores,

            kind="stable"
        )

        # Exclude zero similarity passages
        top_indices = [

            idx for idx in ranked_indices

            if scores[idx] > 0

        ][:top_k]

        results = []

        for rank, idx in enumerate(
            top_indices,
            start=1
        ):

            document = self.metadata.iloc[idx]

            results.append({

                "Rank": rank,

                "Similarity_Score": float(scores[idx]),

                "Vector_ID": int(idx),

                "Chunk_ID": document["Chunk_ID"],

                "Policy_Name": document["Policy_Name"],

                "Section_Number": document["Section_Number"],

                "Section_Heading": document["Section_Heading"],

                "Content": document["Chunk_Text"],

                "Version": document["Version"],

                "Effective_Date": document["Effective_Date"]
            })

        return results
    def _load_tfidf(self):

        """
        Load the fitted TF-IDF vectorizer
        and document matrix.
        """

        artifact = joblib.load(
            self.tfidf_path
        )

        self.tfidf_vectorizer = artifact[
            "vectorizer"
        ]

        self.tfidf_matrix = artifact[
            "matrix"
        ]

        self.tfidf_chunk_ids = artifact[
            "chunk_ids"
        ]

        self.tfidf_version = artifact[
            "sklearn_version"
        ]
    
    def _validate_tfidf(self):

        """
        Validate TF-IDF matrix dimensions
        and policy document alignment.
        """

        # Check document count
        if self.tfidf_matrix.shape[0] != len(
            self.metadata
        ):

            raise ValueError(
                "TF-IDF document count mismatch"
            )

        # Check vocabulary dimensions
        vocabulary_size = len(

            self.tfidf_vectorizer
            .get_feature_names_out()
        )

        if self.tfidf_matrix.shape[1] != vocabulary_size:

            raise ValueError(
                "TF-IDF vocabulary dimension mismatch"
            )

        # Check policy chunk alignment
        metadata_ids = self.metadata[
            "Chunk_ID"
        ].tolist()

        if self.tfidf_chunk_ids != metadata_ids:

            raise ValueError(
                "TF-IDF and metadata alignment mismatch"
            )
    def retrieve(self, query, top_k=None):

        """
        Retrieve banking policy passages
        using weighted reciprocal rank fusion.
        """

        if top_k is None:

            top_k = self.top_k

        self._validate_query(query, top_k)

        candidate_k = max(
            self.candidate_k,
            top_k
        )

        # Semantic retrieval
        semantic_results = self.semantic_search(

            query=query,

            top_k=candidate_k
        )

        # Keyword retrieval
        keyword_results = self.keyword_search(

            query=query,

            top_k=candidate_k
        )

        # Weighted reciprocal rank fusion
        hybrid_results = reciprocal_rank_fusion(

            semantic_results=semantic_results,

            keyword_results=keyword_results,

            top_k=top_k,

            rrf_constant=self.rrf_constant,

            semantic_weight=self.semantic_weight,

            keyword_weight=self.keyword_weight
        )

        return hybrid_results