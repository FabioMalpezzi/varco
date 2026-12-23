# Ask a question about local notes

Two Linux containers use the same Apple GPU. BGE-M3 retrieves one
passage and Qwen answers the question. The terminal prints the passage
and its filename so you can check what the model said.

## Run it

Complete [setup](../../docs/quickstart.md) and download the sample models
with `scripts/fetch-models.sh`. You need the MLX bridge and both MLX
images. Run from the repository root with Docker Desktop running.

```sh
examples/08-rag/run.sh
```

```text
Question: Where does the astronomy club meet?
Answer: Room B-17.
Source: meetings.txt — The astronomy club meets on Fridays in room B-17.
```

Try a different question.

```sh
examples/08-rag/run.sh "What is the name of the rooftop telescope?"
```

With [Kiri 0.3.4 configured for Varco](../../docs/quickstart.md#kiri),
use the same example with the GPU request enabled for both services.

```sh
ENGINE=kiri examples/08-rag/run.sh
```

## Try your own text

Replace the three fictional [notes](notes/) with a few trusted UTF-8
`.txt` files. Use one short passage per file. Each note and the question
must fit within 512 BGE tokens. The index lives in memory for one query.
There is no database to install or refresh.

The closest note always wins, even when none answers the question.
The program prints the source itself. The model can still make mistakes.

[How the two containers use Varco and what the bridge recorded](../../docs/use-cases/rag.md)
