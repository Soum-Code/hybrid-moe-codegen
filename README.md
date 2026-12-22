# Code generation with a LoRA adapter on Qwen2.5-Coder-3B

An experiment: can a small code model be taught to write a short plan before it writes code? I fine-tuned a LoRA adapter on [Qwen2.5-Coder-3B](https://huggingface.co/Qwen/Qwen2.5-Coder-3B) so that its output starts with `<atom>` planning steps and then gives the code inside `<execution>`.

**Status: experiment, not maintained.** There is no benchmark score yet, so I make no claim that the plan improves the code.

The output is meant to look like this:

```text
<atom>the kind of code this is</atom>
<atom>how to structure it</atom>
<atom>the syntax to use</atom>
<execution>
the code
</execution>
```

## What is in here

| Part | Files |
|---|---|
| Trained adapter (LoRA, r=16) | `final_aot_moe_adapter/` |
| Training on Kaggle, on 2,500 code samples | `cloud_injector/train_aot_moe_cloud.py` |
| API, with 4-bit loading on a GPU and FP32 on a CPU | `api.py` |
| Streamlit interface | `app.py` |
| Docker and Cloud Run deployment script | `Dockerfile`, `deploy.ps1` |

## Run it

You need Python 3.10+ and about 16 GB of RAM to run on a CPU.

```bash
git clone https://github.com/Soum-Code/hybrid-moe-codegen.git
cd hybrid-moe-codegen
pip install -r requirements.txt

python -m uvicorn api:app --port 8000
python -m streamlit run app.py   # in a second terminal
```

Keep it on your own machine: `/execute` runs the code it is given in a plain subprocess with a 5-second limit. That is not a sandbox.

## Known limits

- **It is not a Mixture of Experts.** The first version of this repo was a small hybrid MoE model, which is where the name comes from. The current model is one LoRA adapter, and the router in `train_aot_moe.py` is defined but never used.
- **`/generate` ignores the instruction.** It starts the model from `<atom>` alone, so the output doesn't depend on what you ask. `/complete` does use your input.
- **The planning steps in the training data come from simple rules** (for example, "contains a `for` loop"), not from a model that reasons.

## License

[MIT](LICENSE)
