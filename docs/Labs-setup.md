# Labs Setup — How to Run the Course Code

Welcome! This guide shows you how to set up and run the lab notebooks for
**Course 1376: Designing and Deploying AI Agents**.

---

## ⭐ Step 1 (everyone) — Clone the repository to get the latest code

> ### 🚩 Always start here — before anything else.
>
> **Clone the course repository.** This is the **first and most important step**.
> It is how you get the **latest** version of the lab code. Never work from an old
> or hand-copied folder — begin every time by making sure your code is current.
>
> ```bash
> git clone https://github.com/cloudanum/LT-1376-agents.git
> cd LT-1376-agents
> ```

**Already have the repo?** On the course VM the code is already in `~/labs`. Do
**not** re-clone — open a terminal and **pull the latest changes** instead:

```bash
cd ~/labs        # or wherever your copy lives
git pull
```

You need **Git** installed for this step — see [What you will need](#what-you-will-need).

---

## Next — pick your setup path

- **On the course VM** — almost everything else is pre-installed. Go to
  [Path A](#path-a-on-the-course-vm).
- **On your own computer** (Windows, macOS, or Linux) — follow the full setup in
  [Path B](#path-b-on-your-own-computer).

Either way, once the environment is ready you run the labs the same way — see
[Running the Labs](#running-the-labs).

---

## What you will need

| Requirement | Why | Notes |
|-------------|-----|-------|
| **Python 3.10 or newer** | Runs the lab code | 3.11 or 3.12 recommended; the VM uses 3.13 |
| **Git** | Downloads the lab code | [git-scm.com/downloads](https://git-scm.com/downloads) |
| **An editor** — VSCode or Jupyter Lab | Opens and runs the notebooks | VSCode: [code.visualstudio.com](https://code.visualstudio.com) |
| **An OpenAI API key** | Every lab calls the OpenAI API | Required — see [API Keys](#step-3-add-your-api-keys) |
| **A LangSmith API key** | Tracing / observability | Optional — labs still run without it |
| **Internet access** | API calls and (Lab 1) web search | — |

---

## Path A — On the course VM

On the course virtual machine, Python, the editors, and all packages are already
installed, and the API keys are already configured. You only need to open an editor.

> **Don't skip Step 1.** Even on the VM, run `cd ~/labs && git pull` first so you
> have the latest lab code.

**The API keys** live in `/home/student/labs/.env` and are already filled in. You
normally never touch this file. Do not share it.

Use one of the two desktop shortcuts:

| Shortcut | What it does |
|----------|--------------|
| ![VSCode icon](Labs-setup-assets/vscode-icon.png){width=40px} **Lab Code (VSCode)** | Opens the labs project in VSCode |
| ![Jupyter icon](Labs-setup-assets/jupyter-icon.png){width=40px} **Jupyter Labs** | Opens Jupyter Lab in your browser (no login needed) |

Then skip ahead to [Running the Labs](#running-the-labs). On the VM, the VSCode
kernel to choose is **`base (Python 3.13.9)`**.

---

## Path B — On your own computer

You've already cloned the repository in **Step 1** above. Open a terminal, `cd` into
the `LT-1376-agents` folder, and follow these three steps once. After that, you only
need to activate the environment and open an editor.

### Step 1 — Create an isolated environment

An isolated environment keeps the lab's packages separate from the rest of your
system. Pick **one** of the two options below.

**Option 1 — Python venv (built in, no extra tools)**

```bash
# Create it (run once)
python -m venv .venv

# Activate it (run every time you open a new terminal)
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
```

**Option 2 — Conda**

```bash
conda create -n lt1376 python=3.12 -y
conda activate lt1376
```

When the environment is active, your terminal prompt shows its name in parentheses,
e.g. `(.venv)` or `(lt1376)`.

### Step 2 — Install the dependencies

With the environment active, from inside the `LT-1376-agents` folder:

```bash
pip install -r requirements.txt
```

This installs LangChain, LangGraph, LangSmith, ChromaDB, the MCP SDK, OpenAI, and
the other libraries the labs use. It may take a few minutes.

### Step 3 — Add your API keys

The labs read their keys from a file named `.env`. A template is provided — copy it:

```bash
# macOS / Linux:
cp example.env .env
# Windows (PowerShell):
copy example.env .env
```

Open the new `.env` file in any text editor and paste in your keys:

```ini
OPENAI_API_KEY = sk-your-key-here
LANGCHAIN_API_KEY = ls-your-key-here
```

**Where to get the keys:**

- **OpenAI** (required) — sign in at <https://platform.openai.com/api-keys> and
  create a new secret key. Note: using the API requires billing credit on your
  OpenAI account.
- **LangSmith** (optional) — sign in at <https://smith.langchain.com>, open
  *Settings → API Keys*. Without this key the labs still run; you just won't get
  tracing dashboards. You can leave `LANGCHAIN_API_KEY` blank.

> ⚠️ **Never share or commit your `.env` file.** It contains secret keys. The repo
> is already configured to ignore it.

You are now ready — continue to [Running the Labs](#running-the-labs).

---

## Running the Labs

You can use either **VSCode** or **Jupyter Lab**. Both work — pick whichever you prefer.

### Using VSCode

**1. Open the project.** Launch VSCode and open the `LT-1376-agents` folder
(*File → Open Folder*). On the course VM, use the **Lab Code (VSCode)** desktop
shortcut instead.

**2. Install the recommended extensions.** If a popup offers to install recommended
extensions, click **Install**. (They are **Python** and **Jupyter** — the repo lists
them in `.vscode/extensions.json`.)

**3. Open a lab notebook.** In the file panel on the left, expand a lab folder
(e.g. **lab1**) and double-click the file ending in **`.ipynb`**.

**4. Choose the kernel.** A "kernel" is the Python engine that runs your code.
Click **Select Kernel** at the top-right of the notebook, then **Python Environments**,
and choose the environment you created in Path B, Step 1:

- On your own computer — the `.venv` or `lt1376` environment.
- On the course VM — `base (Python 3.13.9)`. Do **not** pick `agent-course-env`
  or `agentcrs`.

**5. Run the code.** Click the **▶ (play)** button to the left of a cell, or press
**Shift + Enter**. Run the cells in order, top to bottom.

### Using Jupyter Lab

**1. Start Jupyter Lab.** With your environment active, from inside the
`LT-1376-agents` folder run:

```bash
jupyter lab
```

Your browser opens automatically. On the course VM, use the **Jupyter Labs** desktop
shortcut instead — it logs you straight in with no password.

**2. Open a lab notebook.** In the file browser on the left, double-click a lab
folder (e.g. **lab1**), then double-click the file ending in **`.ipynb`**.

**3. Run the code.** Click the **▶ (play)** button, or press **Shift + Enter**, to
run a cell. Run the cells in order, top to bottom. The kernel (**Python 3**) is
already correct — you do not need to choose it.

---

## Quick troubleshooting

| Problem | Fix |
|---------|-----|
| **"Could not open requirements file"** | Open the notebook from *inside* its lab folder (e.g. `lab1`), not from elsewhere. In VSCode this is handled automatically by the project settings. |
| **"Missing API key" / authentication error** | Make sure a `.env` file exists (copy it from `example.env`) and contains a valid `OPENAI_API_KEY`. |
| **`ModuleNotFoundError` — a package is missing** | Confirm your environment is **active** (its name shows in your prompt), then re-run `pip install -r requirements.txt`. On the VM, tell your instructor. |
| **Wrong kernel / interpreter in VSCode** | Repeat *Using VSCode → Step 4* and pick the environment you created. |
| **`jupyter: command not found`** | Your environment isn't active, or Jupyter isn't installed — activate it and run `pip install -r requirements.txt` again. |
| **`git: command not found`** | Install Git from <https://git-scm.com/downloads>, or download the repo as a ZIP from GitHub. |
| **No traces in LangSmith** | `LANGCHAIN_API_KEY` is optional. The labs run fine without it; tracing is simply disabled. |

---

## Where to go next

- **Lab reference** — `docs/Lab-Details-for-1376.md` in the repository has detailed,
  step-by-step instructions, success criteria, and quizzes for every lab.
- **Project README** — the repository's `README.md` has a per-lab overview and a
  course map.

Happy building!
