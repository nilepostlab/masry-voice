# Where this project gets a GPU, and where it does not

Decided by the show's owner on 2 January 2027, after a full survey. **No bank card and no personal
data go to any provider.** Any service that asks for a card or a phone verification is refused
without asking again.

## Allowed

| route | what it gives | state |
|---|---|---|
| **Colab free tier** | a T4 while the account's quota lasts | quota is shared and exhausts; the run waits for it to return |
| **AMD AI Developer Program** | credits on AMD Instinct (ROCm) after review | account created and activated 2 Jan; credit request submitted; approval can take up to 5 business days |
| **RunPod Startup Program (Starter)** | $1,000 of credits for startups under $1M raised | application submitted 2 Jan with the project's real numbers (bootstrapped, $0 raised, $0 revenue) |
| **GitHub Actions** | 4 CPU cores, no GPU | data prep, tagging, synthesis of short text, scoring: everything except training |

## Refused, with the reason

| route | why it is out |
|---|---|
| Kaggle | requires phone verification |
| Lightning AI | signup needs a non-virtual phone number |
| Modal | free credit needs phone verification **and** a card |
| Paperspace Gradient | card required |
| Oracle Cloud, Google Cloud free trial | card required, and now refused outright |
| SageMaker Studio Lab | closed to new customers |
| Hugging Face ZeroGPU | 5 GPU minutes a day, inference only, and new Gradio Spaces need PRO |
| A second Colab account | Colab's own FAQ lists using multiple accounts to get around resource limits as prohibited |

## The consequence for the work

Training waits for a GPU that does not need a card. What does not wait is everything measurable on
a CPU: the scorecard baseline (`scorecard-baseline` workflow), the twenty sentences, the fifty
words, and the harness that will judge every candidate voice against the same bar.
