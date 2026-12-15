/// A document represented as `(word_id, frequency)` pairs.
pub type Document = Vec<(usize, usize)>;

/// Lightweight corpus abstraction shared by topic model algorithms.
#[derive(Clone, Debug)]
pub struct TopicCorpus {
    documents: Vec<Document>,
    vocabulary_size: usize,
}

/// CSR corpus where each row is a document and column indices are word IDs.
#[derive(Clone, Debug)]
pub struct CsrCorpus {
    pub indptr: Vec<usize>,
    pub indices: Vec<usize>,
    pub counts: Vec<usize>,
    pub vocabulary_size: usize,
}

impl TopicCorpus {
    /// Build a corpus from token ID sequences.
    pub fn from_documents(
        documents: &[Vec<usize>], vocabulary_size: usize,
    ) -> Result<Self, String> {
        let mut rows = Vec::with_capacity(documents.len());
        for doc in documents {
            let mut row = Vec::<(usize, usize)>::new();
            for &word in doc {
                if word >= vocabulary_size {
                    return Err("word ID outside vocabulary".into());
                }
                if let Some((_, count)) = row.iter_mut().find(|(id, _)| *id == word) {
                    *count += 1;
                } else {
                    row.push((word, 1));
                }
            }
            rows.push(row);
        }
        Ok(Self { documents: rows, vocabulary_size })
    }

    /// Build from CSR arrays. Counts must be positive, and indices in each row unique.
    pub fn from_csr(
        indptr: Vec<usize>, indices: Vec<usize>, counts: Vec<usize>, vocabulary_size: usize,
    ) -> Result<Self, String> {
        CsrCorpus { indptr, indices, counts, vocabulary_size }.into_topic_corpus()
    }

    pub fn from_csr_corpus(csr: CsrCorpus) -> Result<Self, String> { csr.into_topic_corpus() }
    pub fn documents(&self) -> &[Document] { &self.documents }
    pub fn vocabulary_size(&self) -> usize { self.vocabulary_size }
    pub fn len(&self) -> usize { self.documents.len() }
    pub fn is_empty(&self) -> bool { self.documents.is_empty() }
}

impl CsrCorpus {
    pub fn into_topic_corpus(self) -> Result<TopicCorpus, String> {
        if self.indptr.is_empty()
            || self.indptr[0] != 0
            || self.indptr.last() != Some(&self.indices.len())
            || self.indices.len() != self.counts.len()
        {
            return Err("invalid CSR offsets or array lengths".into());
        }
        let mut docs = Vec::with_capacity(self.indptr.len() - 1);
        for bounds in self.indptr.windows(2) {
            let (start, end) = (bounds[0], bounds[1]);
            if start > end || end > self.indices.len() {
                return Err("invalid CSR offsets".into());
            }
            let mut doc = Vec::with_capacity(end - start);
            for p in start..end {
                if self.indices[p] >= self.vocabulary_size {
                    return Err("word ID outside vocabulary".into());
                }
                if self.counts[p] == 0 {
                    return Err("word frequencies must be positive".into());
                }
                doc.push((self.indices[p], self.counts[p]));
            }
            docs.push(doc);
        }
        Ok(TopicCorpus { documents: docs, vocabulary_size: self.vocabulary_size })
    }
}
