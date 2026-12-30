# Distill-ICL

This repository contains the code for our ICLR 2027 submission, *Distilling Reasoning Chain and Chain-Local Experiences for Few-Shot Multimodal In-Context Learning*.

### Installation

Use Python 3.12 and install the dependencies from [requirements.txt](requirements.txt).

```bash
python -m pip install -r requirements.txt
```

### Input

Save one episode as `episode.json`. Supply at least two labeled support examples and one query. Image paths are relative to the JSON file. Use PNG or JPEG images. Each query needs a distinct image that does not appear in the support set.

```json
{
  "task": "Color identification",
  "support": [
    {
      "image": "red.png",
      "question": "What color is the square?",
      "options": {"A": "red", "B": "blue"},
      "answer": "A"
    },
    {
      "image": "blue.png",
      "question": "What color is the square?",
      "options": {"A": "red", "B": "blue"},
      "answer": "B"
    }
  ],
  "queries": [
    {
      "image": "query.png",
      "question": "What color is the square?",
      "options": {"A": "red", "B": "blue"}
    }
  ]
}
```

Use a single uppercase letter for each option key. To score both methods, include an `answer` key in every query. Query answers are used only for scoring. If equivalent classes have different names, supply a consistent `class_id` for every support example.

### Running an episode

Check the input and print a lower bound on the number of API requests without connecting to a provider.

```bash
python run.py episode.json --dry-run
```

For inference, set the environment variables `API_BASE`, `MODEL`, and `MODEL_API_KEY`. Choose a model that accepts images as data URLs and supports JSON responses through the Chat Completions API. The client appends `/chat/completions` to the base URL.

The following command sends images and text to the selected provider and may incur charges.

```bash
python run.py episode.json --search 50 --rollouts 20
```

The defaults are 50 search simulations and 20 rollouts per support example. Use `--max-calls` to cap HTTP attempts, including retries. Reaching the cap before completion stops the run without saving a partial result.

### Output

The command above writes `episode.S50.N20.result.json` next to the input file. It contains the chain, search trace, rollouts, node statistics, visual cues, API usage, and predictions under `answers`. Each prediction pair contains `base` and `full`. If all queries are labeled, `correct` reports the number of correct predictions for each method. Existing result files are never overwritten.
