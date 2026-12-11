"""Retriever LangChain sur les rapports d'anomalies (TF-IDF, sans service externe)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict
from sklearn.feature_extraction.text import TfidfVectorizer


def bugs_to_documents(df: pd.DataFrame) -> list[Document]:
    return [
        Document(
            page_content=f"{r.summary}\n{r.description}",
            metadata={"id": int(r.id), "summary": r.summary, "component": r.component,
                      "severity": r.severity, "created_date": r.created_date},
        )
        for r in df.itertuples()
    ]


class TfidfBugRetriever(BaseRetriever):
    """Retriever TF-IDF (mots 1-2 grammes). Le titre est pondéré x2."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    documents: list[Document]
    vectorizer: Any = None
    matrix: Any = None
    k: int = 5

    @classmethod
    def from_documents(cls, documents: list[Document], k: int = 5) -> "TfidfBugRetriever":
        vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, strip_accents="unicode",
                              stop_words="english")
        texts = [f"{d.metadata['summary']} {d.page_content}" for d in documents]
        return cls(documents=documents, vectorizer=vec, matrix=vec.fit_transform(texts), k=k)

    def search(self, query: str, k: int | None = None) -> list[tuple[Document, float]]:
        q = self.vectorizer.transform([query])
        sims = (self.matrix @ q.T).toarray().ravel()
        top = np.argsort(-sims)[: k or self.k]
        return [(self.documents[i], float(sims[i])) for i in top if sims[i] > 0]

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun
                                ) -> list[Document]:
        return [d for d, _ in self.search(query)]
