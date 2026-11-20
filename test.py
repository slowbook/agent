examples = [
    # QUESTION 01
    {
        "inputs": {
            "question": 'According to Figure 1 in the paper I uploaded, explain the overall Transformer architecture and how information flows from the input sequence through the encoder and decoder to the output probabilities.',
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

Evaluation guidance (not a separate claim): Explain the main information flow from encoder input through decoder output; do not reproduce the diagram.""",
        },
    },
    # QUESTION 02
    {
        "inputs": {
            "question": 'According to the paper I uploaded, how many layers are there in the Transformer encoder and decoder, and what is d_model in the base configuration?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The Transformer encoder has 6 identical layers.
2. The Transformer decoder has 6 identical layers.
3. The base Transformer uses d_model = 512.""",
        },
    },
    # QUESTION 03
    {
        "inputs": {
            "question": 'According to the paper I uploaded, what are the two main sublayers in a Transformer encoder layer, and how are residual connections and layer normalization applied?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Each encoder layer contains a multi-head self-attention sublayer and a position-wise feed-forward sublayer.
2. A residual connection surrounds each sublayer by adding the sublayer input to its output.
3. Layer normalization is applied after each residual addition.
4. Each sublayer produces an output representation with dimension d_model; in the base model, d_model = 512.
5. Using the same d_model dimension allows the residual input and sublayer output to be added.""",
        },
    },
    # QUESTION 04
    {
        "inputs": {
            "question": 'Based on the paper I uploaded, compare the three ways multi-head attention is used in the Transformer: encoder self-attention, decoder self-attention, and encoder-decoder attention. In each case, where do the queries, keys, and values come from?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. In encoder self-attention, queries, keys, and values all come from the output of the previous encoder layer; in the first layer, they come from input token embeddings combined with positional encodings.
2. In decoder self-attention, queries, keys, and values all come from the output of the previous decoder layer; in the first layer, they come from shifted output embeddings combined with positional encodings.
3. In encoder-decoder attention, queries come from the previous decoder layer.
4. In encoder-decoder attention, keys and values come from the encoder output.
5. Encoder-decoder attention allows every decoder position to attend to all positions in the input sequence.

Evaluation guidance (not a separate claim): Keep the query, key, and value sources for the three attention mechanisms distinct.""",
        },
    },
    # QUESTION 05
    {
        "inputs": {
            "question": "According to the uploaded paper, what is the purpose of masking in the Transformer's decoder self-attention?",
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Masking prevents a decoder position from attending to subsequent (future) positions, preserving the decoder's autoregressive property.
2. As a result, a prediction at position i can depend only on known output positions before i.
3. The paper implements masking by setting attention scores for illegal connections to negative infinity before softmax.
4. After softmax, illegal connections have zero attention probability.""",
        },
    },
    # QUESTION 06
    {
        "inputs": {
            "question": 'Based on the uploaded paper, how is scaled dot-product attention computed, and why are the query-key dot products divided by the square root of the key dimension?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Scaled dot-product attention computes query-key dot products, divides them by sqrt(d_k), and applies softmax to obtain attention weights.
2. The attention weights are used to calculate a weighted sum of the values.
3. The paper gives the formula Attention(Q,K,V) = softmax(QK^T / sqrt(d_k))V.
4. For large d_k, unscaled query-key dot products can grow large in magnitude and push softmax into regions with extremely small gradients.
5. Scaling the dot products by 1/sqrt(d_k) is intended to counteract this effect.""",
        },
    },
    # QUESTION 07
    {
        "inputs": {
            "question": 'According to the paper I uploaded, how does multi-head attention combine the outputs of its individual heads?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Queries, keys, and values are each projected multiple times using different learned linear projections.
2. An attention operation is performed in parallel on each projected set, producing one output per head.
3. The outputs of the heads are concatenated.
4. The concatenated representation is passed through a final learned linear projection W^O.""",
        },
    },
    # QUESTION 08
    {
        "inputs": {
            "question": 'Based on the paper I uploaded, what is the main advantage of using multiple attention heads instead of one attention head?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Multiple heads allow the model to jointly attend to information from different representation subspaces and at different positions.
2. The paper notes that averaging within a single attention head inhibits this ability.
3. The separate attention heads perform their operations in parallel.""",
        },
    },
    # QUESTION 09
    {
        "inputs": {
            "question": 'Based on the paper I uploaded, how many attention heads are used in the base Transformer, and what are the key and value dimensions of each head?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The base Transformer uses 8 attention heads.
2. Each head has key dimension d_k = 64 and value dimension d_v = 64.
3. These dimensions are each equal to d_model / h = 512 / 8 = 64.""",
        },
    },
    # QUESTION 10
    {
        "inputs": {
            "question": 'According to the uploaded paper, what is the inner dimension d_ff of the position-wise feed-forward network in the base Transformer?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The base Transformer uses d_ff = 2048.
2. The feed-forward network projects representations from d_model = 512 to 2048 dimensions and then back to 512 dimensions.
3. The feed-forward network consists of two linear transformations.
4. A ReLU activation is applied between the two linear transformations.""",
        },
    },
    # QUESTION 11
    {
        "inputs": {
            "question": 'According to the paper I uploaded, how does the Transformer convert its decoder output into next-token probabilities?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The decoder output is passed through a learned linear transformation that maps each decoder representation to one score per vocabulary token.
2. A softmax converts those scores into next-token probabilities.""",
        },
    },
    # QUESTION 12
    {
        "inputs": {
            "question": 'Based on the uploaded paper, where are positional encodings added in the Transformer?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Positional encodings are added to the input embeddings at the bottom of both the encoder and decoder stacks.
2. Positional encodings have the same dimension, d_model, as the embeddings, allowing them to be summed.""",
        },
    },
    # QUESTION 13
    {
        "inputs": {
            "question": 'According to the paper I uploaded, which functions are used to create sinusoidal positional encodings?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The paper uses sine functions for even positional-encoding dimensions: PE_(pos,2i) = sin(pos / 10000^(2i/d_model)).
2. The paper uses cosine functions for odd positional-encoding dimensions: PE_(pos,2i+1) = cos(pos / 10000^(2i/d_model)).
3. In the formulas, pos represents the token position and i represents the dimension index.
4. The wavelengths form a geometric progression from 2π to 10000 · 2π.""",
        },
    },
    # QUESTION 14
    {
        "inputs": {
            "question": 'According to Table 1 in the uploaded paper, how do self-attention, recurrent layers, convolutional layers, and restricted self-attention compare in complexity, sequential operations, and maximum path length?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Self-attention has per-layer complexity O(n^2 d), requires O(1) sequential operations, and has maximum path length O(1).
2. Recurrent layers have per-layer complexity O(n d^2), require O(n) sequential operations, and have maximum path length O(n).
3. Convolutional layers have per-layer complexity O(k n d^2), require O(1) sequential operations, and have maximum path length O(log_k(n)).
4. Restricted self-attention has per-layer complexity O(r n d), requires O(1) sequential operations, and has maximum path length O(n/r).

Evaluation guidance (not a separate claim): Use the Table 1 values. Here n is sequence length, d is representation dimension, k is convolution kernel size, and r is the neighborhood size in restricted self-attention.""",
        },
    },
    # QUESTION 15
    {
        "inputs": {
            "question": 'According to the paper I uploaded, what limitations of recurrent and convolutional sequence models motivated the Transformer? Explain how self-attention addresses those limitations.',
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

Evaluation guidance (not a separate claim): Connect the limitations of recurrent and convolutional models to the Transformer design choices.""",
        },
    },
    # QUESTION 16
    {
        "inputs": {
            "question": 'According to Figure 3 in the uploaded paper, what long-distance dependency does the illustrated attention pattern capture?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Figure 3 shows an encoder self-attention pattern from layer 5 of the 6-layer encoder.
2. The example focuses on the word “making”.
3. The illustrated attention connects “making” with the distant completion of the phrase “making ... more difficult”.
4. Multiple attention heads attend to this distant dependency despite the intervening words.
5. The example illustrates that self-attention can connect words that are far apart in a sequence.

Evaluation guidance (not a separate claim): Explain what the example illustrates about connecting distant words.""",
        },
    },
    # QUESTION 17
    {
        "inputs": {
            "question": "Based on Figure 4 in the paper I uploaded, what kind of linguistic relationship do the illustrated attention heads appear to capture, and what is notable about their attention to the word 'its'?",
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Figure 4 shows two encoder self-attention heads from layer 5 of the 6-layer encoder.
2. The paper describes these heads as apparently involved in anaphora resolution.
3. Figure 4 shows the attention distribution associated with the word “its” for heads 5 and 6.
4. The attention distribution for “its” is described as very sharp.
5. The sharp distribution indicates focused attention on particular positions in the sentence.

Evaluation guidance (not a separate claim): Use the qualification “apparently involved”; the visualization does not prove perfect anaphora resolution.""",
        },
    },
    # QUESTION 18
    {
        "inputs": {
            "question": 'According to Figure 5 in the uploaded paper, what do the two illustrated attention heads suggest about the behavior of different heads?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Figure 5 shows two different encoder self-attention heads from layer 5 of the 6-layer encoder.
2. The two heads exhibit different attention patterns.
3. The patterns appear related to the structure of the sentence.
4. The authors state that different attention heads have learned to perform different tasks.""",
        },
    },
    # QUESTION 19
    {
        "inputs": {
            "question": 'According to the paper I uploaded, what training data and tokenization approaches were used for the WMT 2014 English-to-German and English-to-French experiments?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The English-to-German experiment used the WMT 2014 English-German dataset, which contained about 4.5 million sentence pairs.
2. The English-to-German sentences were encoded using byte-pair encoding (BPE) with a shared source-target vocabulary of about 37,000 tokens.
3. The English-to-French experiment used the WMT 2014 English-French dataset, which contained about 36 million sentences.
4. The English-to-French experiment used a word-piece vocabulary of 32,000 tokens.
5. Sentence pairs were batched together by approximate sequence length.
6. Each training batch contained approximately 25,000 source tokens.
7. Each training batch contained approximately 25,000 target tokens.""",
        },
    },
    # QUESTION 20
    {
        "inputs": {
            "question": 'According to the uploaded paper, what hardware was used to train the Transformer, and how long did training take for the base and big models?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. Training used one machine with 8 NVIDIA P100 GPUs.
2. The base models were trained for 100,000 steps, taking approximately 12 hours.
3. The big models were trained for 300,000 steps, taking approximately 3.5 days.""",
        },
    },
    # QUESTION 21
    {
        "inputs": {
            "question": 'Based on the uploaded paper, which optimizer did the authors use, and how did their learning-rate schedule change during training?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The authors used the Adam optimizer with beta_1 = 0.9, beta_2 = 0.98, and epsilon = 10^-9.
2. The learning rate increased linearly during the initial warmup period, which lasted 4,000 training steps.
3. After warmup, the learning rate decreased proportionally to the inverse square root of the step number.
4. The learning-rate formula includes a scaling factor of d_model^(-0.5).""",
        },
    },
    # QUESTION 22
    {
        "inputs": {
            "question": 'According to the paper I uploaded, which regularization methods were used during Transformer training, and what effect did label smoothing have?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The authors applied dropout to each sublayer's output before adding it to the sublayer input and applying layer normalization.
2. Dropout was also applied to the sums of embeddings and positional encodings in both the encoder and decoder stacks.
3. The base model used a dropout rate of 0.1.
4. The authors used label smoothing with epsilon_ls = 0.1.
5. Label smoothing worsened perplexity.
6. Label smoothing improved accuracy and BLEU score.""",
        },
    },
    # QUESTION 23
    {
        "inputs": {
            "question": 'According to Table 2 in the uploaded paper, what BLEU scores did the Transformer base and big models achieve on WMT 2014 English-to-German and English-to-French? What do the reported training-cost figures indicate?',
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

Source note (not a separate claim): Version-specific discrepancy: Section 6.1 prose reports 41.0 BLEU for the English-to-French big model, while Table 2 displays 41.8. Because this question explicitly asks about Table 2, the required value is 41.8.""",
        },
    },
    # QUESTION 24
    {
        "inputs": {
            "question": 'Based on the uploaded paper, what decoding strategy and settings did the authors use when generating translations during inference?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The authors used beam search during translation inference with a beam size of 4.
2. The length-penalty parameter was alpha = 0.6.
3. The maximum output length was set to the input length plus 50 tokens.
4. Generation was terminated early when possible.
5. The decoding hyperparameters were selected after experimentation on the development set.""",
        },
    },
    # QUESTION 25
    {
        "inputs": {
            "question": 'According to the paper I uploaded, which additional task did the authors use to test whether the Transformer could generalize beyond machine translation, and what were the main training setups?',
        },
        "outputs": {
            "reference_answer": """Required claims:
1. The authors evaluated the Transformer on English constituency parsing.
2. The parsing model had 4 Transformer layers and used d_model = 1024.
3. The WSJ-only setup used the Wall Street Journal portion of the Penn Treebank, which contained about 40,000 training sentences.
4. The authors also trained a semi-supervised model using the larger high-confidence corpus and the BerkleyParser corpus (spelled this way in the paper’s Section 6.3).
5. The semi-supervised corpora contained approximately 17 million sentences.
6. The WSJ-only setup used a vocabulary of 16,000 tokens.
7. The semi-supervised setup used a vocabulary of 32,000 tokens.
8. The parsing task has strong structural constraints on its output.
9. The parsing output is significantly longer than the input.""",
        },
    },
]