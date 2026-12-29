::: ragas.embeddings
    options:
        members_order: "source"

## Local batched embeddings with Infinity

Install `infinity-emb[torch]` and create one `SyncEngineArray` for the evaluation.
Use its served model name in Ragas. The same engine handles synchronous calls
and batches concurrent asynchronous requests on its own background loop.

```python
import asyncio

from infinity_emb import EngineArgs, SyncEngineArray
from ragas.embeddings.base import embedding_factory


def evaluate():
    args = EngineArgs(
        model_name_or_path="BAAI/bge-small-en-v1.5",
        served_model_name="local",
        trust_remote_code=False,
    )
    client = SyncEngineArray.from_args([args])
    try:
        embeddings = embedding_factory("infinity", model="local", client=client)
        query = embeddings.embed_text("Where is the station?")
        passages = asyncio.run(embeddings.aembed_texts(["Near the river.", "In town."]))
        return query, passages
    finally:
        client.stop()


query, passages = evaluate()
```
