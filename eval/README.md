# Evaluation questions

Two files, same columns, so results can be reported per author:

- `questions_you.csv`: questions written by a person (Aditya)
- `questions_drafted.csv`: questions drafted by an LLM (Claude) from randomly sampled paragraphs, then checked

| Column | What to put |
|---|---|
| `id` | unique, e.g. `Y01`, `Y02` … |
| `question` | as a soldier or staff officer would ask it, **in your own words**. Don't copy the manual's sentence: that makes keyword search look better than it is. |
| `answer` | a short reference answer (one or two sentences) |
| `gold` | the citation(s) that contain the answer, **exactly as `find.py` prints them**, separated by ` \| ` if the answer is in several places (e.g. a glossary entry and a chapter paragraph) |
| `type` | `answerable`, or `unanswerable` for questions the manuals do not answer (leave `gold` empty) |
| `notes` | optional |

## How to write one

1. Pick something you want to know: a definition, a fact ("how many lines does a 9-line MEDEVAC request have?"), a procedure, what goes on a line of a report, a responsibility ("who approves …").
2. Find where it is answered:
   ```bash
   python scripts/find.py "your words here"
   python scripts/find.py "your words" --doc "FM 3-08" --full     # one manual, whole passages
   ```
3. Copy the citation in square brackets into `gold`. If the answer is in more than one place, list all of them.
4. Also write a few **unanswerable** questions that sound like they belong (e.g. about a weapon system or procedure these 13 manuals don't cover). The assistant must say "not in the documents" for these. Check with `find.py` that the answer really is absent.
5. Validate:
   ```bash
   python scripts/check_questions.py
   ```

Edit the CSV in LibreOffice/Excel or a text editor; keep commas inside a cell in "double quotes".
Aim for about 20 questions (15 answerable, 5 unanswerable). Quality beats quantity.
