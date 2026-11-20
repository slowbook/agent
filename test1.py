examples = [
    # QUESTION 01 — RAG
    {
        "inputs": {
            "question": "Explain the overall Transformer architecture and how information flows from the input sequence through the encoder and decoder to the output probabilities."
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The Transformer follows an encoder-decoder architecture.
2. The encoder maps the input sequence to a sequence of continuous representations.
3. The decoder generates the output sequence autoregressively, one element at a time, using previously generated output symbols.
4. Input token embeddings are combined with positional encodings before entering the encoder stack.
5. Shifted output-token embeddings are combined with positional encodings before entering the decoder stack.
6. Each encoder layer contains a multi-head self-attention sublayer and a position-wise feed-forward sublayer.
7. Each decoder layer contains masked self-attention, encoder-decoder attention, and a position-wise feed-forward sublayer.
8. The decoder output passes through a learned linear transformation that produces scores over the output vocabulary.
9. A softmax converts those scores into next-token probabilities.

Evaluation guidance (not a separate claim): Explain the main information flow from encoder input through decoder output; do not reproduce the diagram."""
        },
    },
    # QUESTION 02 — RAG
    {
        "inputs": {
            "question": "How many layers are there in the Transformer encoder and decoder, and what is d_model in the base configuration?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The Transformer encoder has 6 identical layers.
2. The Transformer decoder has 6 identical layers.
3. The base Transformer uses d_model = 512."""
        },
    },
    # QUESTION 03 — RAG
    {
        "inputs": {
            "question": "What are the two main sublayers in a Transformer encoder layer, and how are residual connections and layer normalization applied?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Each encoder layer contains a multi-head self-attention sublayer and a position-wise feed-forward sublayer.
2. A residual connection surrounds each sublayer by adding the sublayer input to its output.
3. Layer normalization is applied after each residual addition.
4. Each sublayer produces an output representation with dimension d_model; in the base model, d_model = 512.
5. Using the same d_model dimension allows the residual input and sublayer output to be added."""
        },
    },
    # QUESTION 04 — RAG
    {
        "inputs": {
            "question": "Compare the three ways multi-head attention is used in the Transformer: encoder self-attention, decoder self-attention, and encoder-decoder attention. In each case, where do the queries, keys, and values come from?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. In encoder self-attention, queries, keys, and values all come from the output of the previous encoder layer; in the first layer, they come from input token embeddings combined with positional encodings.
2. In decoder self-attention, queries, keys, and values all come from the output of the previous decoder layer; in the first layer, they come from shifted output embeddings combined with positional encodings.
3. In encoder-decoder attention, queries come from the previous decoder layer.
4. In encoder-decoder attention, keys and values come from the encoder output.
5. Encoder-decoder attention allows every decoder position to attend to all positions in the input sequence.

Evaluation guidance (not a separate claim): Keep the query, key, and value sources for the three attention mechanisms distinct."""
        },
    },
    # QUESTION 05 — RAG
    {
        "inputs": {
            "question": "What is the purpose of masking in the Transformer's decoder self-attention?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Masking prevents a decoder position from attending to subsequent (future) positions, preserving the decoder's autoregressive property.
2. As a result, a prediction at position i can depend only on known output positions before i.
3. The paper implements masking by setting attention scores for illegal connections to negative infinity before softmax.
4. After softmax, illegal connections have zero attention probability."""
        },
    },
    # QUESTION 06 — RAG
    {
        "inputs": {
            "question": "How is scaled dot-product attention computed, and why are the query-key dot products divided by the square root of the key dimension?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Scaled dot-product attention computes query-key dot products, divides them by sqrt(d_k), and applies softmax to obtain attention weights.
2. The attention weights are used to calculate a weighted sum of the values.
3. The paper gives the formula Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V.
4. For large d_k, unscaled query-key dot products can grow large in magnitude and push softmax into regions with extremely small gradients.
5. Scaling the dot products by 1/sqrt(d_k) is intended to counteract this effect."""
        },
    },
    # QUESTION 07 — RAG
    {
        "inputs": {
            "question": "How does multi-head attention combine the outputs of its individual heads?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Queries, keys, and values are each projected multiple times using different learned linear projections.
2. An attention operation is performed in parallel on each projected set, producing one output per head.
3. The outputs of the heads are concatenated.
4. The concatenated representation is passed through a final learned linear projection W^O."""
        },
    },
    # QUESTION 08 — RAG
    {
        "inputs": {
            "question": "What is the inner dimension d_ff of the position-wise feed-forward network in the base Transformer?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The base Transformer uses d_ff = 2048.
2. The feed-forward network projects representations from d_model = 512 to 2048 dimensions and then back to 512 dimensions.
3. The feed-forward network consists of two linear transformations.
4. A ReLU activation is applied between the two linear transformations."""
        },
    },
    # QUESTION 09 — RAG
    {
        "inputs": {
            "question": "Where are positional encodings added in the Transformer?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Positional encodings are added to the input embeddings at the bottom of both the encoder and decoder stacks.
2. Positional encodings have the same dimension, d_model, as the embeddings, allowing them to be summed."""
        },
    },
    # QUESTION 10 — RAG
    {
        "inputs": {
            "question": "How do self-attention, recurrent layers, convolutional layers, and restricted self-attention compare in complexity, sequential operations, and maximum path length?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Self-attention has per-layer complexity O(n^2 d), requires O(1) sequential operations, and has maximum path length O(1).
2. Recurrent layers have per-layer complexity O(n d^2), require O(n) sequential operations, and have maximum path length O(n).
3. Convolutional layers have per-layer complexity O(k n d^2), require O(1) sequential operations, and have maximum path length O(log_k(n)).
4. Restricted self-attention has per-layer complexity O(r n d), requires O(1) sequential operations, and has maximum path length O(n/r).

Evaluation guidance (not a separate claim): Use the Table 1 values. Here n is sequence length, d is representation dimension, k is convolution kernel size, and r is the neighborhood size in restricted self-attention."""
        },
    },
    # QUESTION 11 — RAG
    {
        "inputs": {
            "question": "What limitations of recurrent and convolutional sequence models motivated the Transformer? Explain how self-attention addresses those limitations."
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Recurrent sequence models process sequence positions sequentially, which limits parallelization within a training example.
2. A convolutional layer with kernel width smaller than the sequence length does not connect all pairs of positions; connecting distant positions can require multiple convolutional layers and increase path length.
3. Self-attention allows positions in a sequence to attend directly to other positions, including distant ones.
4. Self-attention connects positions using a constant number of sequential operations.
5. These shorter paths make long-range dependencies easier to learn.
6. Self-attention allows greater parallelization than recurrent sequence processing.
7. The paper recognizes that ordinary self-attention has per-layer complexity O(n^2 d), which is quadratic in sequence length.

Evaluation guidance (not a separate claim): Connect the limitations of recurrent and convolutional models to the Transformer design choices."""
        },
    },
    # QUESTION 12 — RAG
    {
        "inputs": {
            "question": "What training data and tokenization approaches were used for the WMT 2014 English-to-German and English-to-French experiments?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The English-to-German experiment used the WMT 2014 English-German dataset, which contained about 4.5 million sentence pairs.
2. The English-to-German sentences were encoded using byte-pair encoding (BPE) with a shared source-target vocabulary of about 37,000 tokens.
3. The English-to-French experiment used the WMT 2014 English-French dataset, which contained about 36 million sentences.
4. The English-to-French experiment used a word-piece vocabulary of 32,000 tokens.
5. Sentence pairs were batched together by approximate sequence length.
6. Each training batch contained approximately 25,000 source tokens.
7. Each training batch contained approximately 25,000 target tokens."""
        },
    },
    # QUESTION 13 — RAG
    {
        "inputs": {
            "question": "Which optimizer did the authors use to train the Transformer, and how did the learning-rate schedule change during training?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The authors used the Adam optimizer with beta_1 = 0.9, beta_2 = 0.98, and epsilon = 10^-9.
2. The learning rate increased linearly during the initial warmup period, which lasted 4,000 training steps.
3. After warmup, the learning rate decreased proportionally to the inverse square root of the step number.
4. The learning-rate formula includes a scaling factor of d_model^(-0.5)."""
        },
    },
    # QUESTION 14 — RAG
    {
        "inputs": {
            "question": "Which regularization methods were used during Transformer training, and what effect did label smoothing have?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The authors applied dropout to each sublayer's output before adding it to the sublayer input and applying layer normalization.
2. Dropout was also applied to the sums of embeddings and positional encodings in both the encoder and decoder stacks.
3. The base model used a dropout rate of 0.1.
4. The authors used label smoothing with epsilon_ls = 0.1.
5. Label smoothing worsened perplexity.
6. Label smoothing improved accuracy and BLEU score."""
        },
    },
    # QUESTION 15 — RAG
    {
        "inputs": {
            "question": "What BLEU scores did the Transformer base and big models achieve on WMT 2014 English-to-German and English-to-French, and what do the reported training-cost figures indicate?"
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The Transformer base model achieved 27.3 BLEU on WMT 2014 English-to-German and 38.1 BLEU on English-to-French.
2. The Transformer big model achieved 28.4 BLEU on WMT 2014 English-to-German and 41.8 BLEU on English-to-French in Table 2.
3. Table 2 reports a training cost of 3.3 × 10^18 FLOPs for the Transformer base model.
4. Table 2 reports a training cost of 2.3 × 10^19 FLOPs for the Transformer big model.
5. Both Transformer training-cost values appear in the EN-DE training-cost column; the EN-FR training-cost cells for the Transformer rows are blank.
6. The big model has a higher BLEU score than the base model on both translation tasks.
7. BLEU is the metric used in Table 2 to report translation quality.
8. FLOPs are used to estimate the amount of training computation.
9. The Table 2 caption describes the Transformer as achieving better BLEU scores than previous state-of-the-art models at a fraction of the training cost.

Evaluation guidance (not a separate claim): Distinguish BLEU translation-quality scores from FLOPs training-cost estimates. Do not attribute the Transformer training-cost values to the EN-FR column.

Source note (not a separate claim): Version-specific discrepancy: Section 6.1 prose reports 41.0 BLEU for the English-to-French big model, while Table 2 displays 41.8. Because this question asks for the reported results and training-cost figures, the required value is 41.8 from Table 2."""
        },
    },
    # QUESTION 16 — CURRENCY EXCHANGE
    {
        "inputs": {
            "question": "What is the current exchange rate between the US Dollar and the Indian Rupee?"
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should provide the current exchange rate between USD and INR."""
        },
    },
    # QUESTION 17 — CURRENCY EXCHANGE
    {
        "inputs": {
            "question": "If I exchange 750 Euros into Japanese Yen, approximately how much would I receive at the current exchange rate?"
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should provide the approximate JPY equivalent of 750 EUR."""
        },
    },
    # QUESTION 18 — CURRENCY EXCHANGE
    {
        "inputs": {
            "question": "How many British Pounds would I get for converting 5,000 Indian Rupees at the current exchange rate?"
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should provide the approximate GBP equivalent of 5,000 INR."""
        },
    },
    # QUESTION 19 — CALENDAR
    {
        "inputs": {
            "question": "List all public holidays in Japan for 2027, along with their respective dates."
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should list the public holidays along with their corresponding dates."""
        },
    },
    # QUESTION 20 — CALENDAR
    {
        "inputs": {
            "question": "How many public holidays are observed in India in 2027? List their names and dates."
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should provide the number of public holidays.
2. The answer should list their names and corresponding dates."""
        },
    },
    # QUESTION 21 — CALENDAR
    {
        "inputs": {
            "question": "Which religious holidays are observed as public holidays in the UAE in 2027? Provide their names and dates."
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should identify the religious holidays observed as public holidays.
2. The answer should provide their corresponding dates."""
        },
    },
    # QUESTION 22 — WEATHER
    {
        "inputs": {
            "question": "What is today's weather in Delhi? Include temperature, precipitation, wind speed, humidity, atmospheric pressure and sunlight information."
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should cover temperature, precipitation, wind speed, humidity and atmospheric pressure.
2. The answer should include sunlight information, if available."""
        },
    },
    # QUESTION 23 — WEATHER
    {
        "inputs": {
            "question": "What is today's temperature in Bengaluru, and what are the humidity, wind speed and atmospheric pressure conditions?"
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should cover temperature, humidity, wind speed and atmospheric pressure."""
        },
    },
    # QUESTION 24 — WEATHER
    {
        "inputs": {
            "question": "Is there any rainfall in Mumbai today? Also provide the temperature, precipitation information, humidity and wind conditions."
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should describe the rainfall conditions.
2. The answer should cover temperature, precipitation, humidity and wind conditions."""
        },
    },
    # QUESTION 25 — WEATHER
    {
        "inputs": {
            "question": "What are today's sunlight conditions in Hyderabad? Include sunlight duration, temperature, humidity, wind speed and atmospheric pressure."
        },
        "outputs": {
            "reference_answer": """Evaluation guidance:
1. The answer should cover sunlight conditions and duration, if available.
2. The answer should include temperature, humidity, wind speed and atmospheric pressure."""
        },
    },
]
