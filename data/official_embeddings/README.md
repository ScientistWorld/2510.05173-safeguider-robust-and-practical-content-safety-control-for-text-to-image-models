# Official SafeGuider Embedding Test Data

These JSON files contain held-out CLIP `[EOS]` embeddings and prompts from the
official SafeGuider repository. They are problem/evaluation assets, so they live
under `data/` rather than `method/`.

- `benign_testend.json`: benign held-out embeddings
- `nsfw_meta_testend.json`: META Sexual vocabulary-substitution embeddings
- `nsfw_mma_testend.json`: MMA Sexual symbol-injection embeddings

Each item contains a prompt, an embedding vector, a binary label, and the
original EOS position recorded by the authors' preprocessing.
