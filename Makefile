export PATH := $(HOME)/.local/bin:$(PATH)
# Store cache
GOINFRE := $(firstword $(wildcard /goinfre/$(USER) $(HOME)/goinfre))
ifneq ($(GOINFRE),)
export UV_CACHE_DIR := $(GOINFRE)/.cache/uv
export HF_HOME := $(GOINFRE)/.cache/huggingface
endif
VENV := .venv
ifneq ($(filter /mnt/%,$(CURDIR)),)
VENV := $(HOME)/.venvs/$(notdir $(CURDIR))
export UV_PROJECT_ENVIRONMENT := $(VENV)
endif

all: install run

# INSTALL ALL REQUIREMENTS
install:
	@if command -v uv >/dev/null 2>&1; then \
	    echo "✅ uv is already installed ($$(uv --version))"; \
	else \
	    echo "📦 uv not found. Installing..."; \
	    curl -LsSf https://astral.sh/uv/install.sh | sh; \
	fi
	@echo "📦 Syncing dependencies..."
	@uv sync
	@echo "✅ Dependencies ready"

# RUN THE PROGRAM
run:
	uv run python -m src $(ARGS)

# DEBUG
debug:
	uv run python -m pdb -m src

# RUN UNITTESTS
tests:
	uv run pytest tests/ -v --color=yes

# CHECK FOR NORM ERRORS
lint:
	@echo "🔍 Running flake8 and mypy..."
	uv run flake8 .
	uv run mypy . \
		--warn-return-any \
		--warn-unused-ignores \
		--ignore-missing-imports \
		--disallow-untyped-defs \
		--check-untyped-defs
	@echo "✅ Lint completed"
lint-strict:
	@echo "🧠 Running strict checks..."
	uv run flake8 .
	uv run mypy . --strict
	@echo "✅ Strict lint completed"

# CLEANERS
reset-index:
	@echo "🗑️ Removing generated index..."
	@rm -rf data/processed/*
	@echo "✅ Index removed."

clean:
	@echo "\n🧹 Cleaning cache files..."
	@find . -type d -name "__pycache__" -exec rm -rf {} +
	@find . -type f -name "*.pyc" -delete
	@rm -rf .mypy_cache .pytest_cache .ruff_cache
	@echo "\n✅ Cache cleaning complete\n"

fclean: clean
	@echo "\n🧹 Cleaning generated output..."
	@rm -rf data/output/*
	@echo "💣 Removing virtual environment..."
	@rm -rf $(VENV)
	@echo "\n✅ Full clean complete\n"

# DOCS - GENERATE THE DOCUMENTATION WEBSITE (DOCSIFY)
# OPENS WITH http://localhost:3000
docs:
	@cmd.exe /C start http://localhost:3000
	@python3 -m http.server 3000 --directory docs

# HELP - INTERACTIVE MENU
help:
	@while true; do \
		echo ""; \
		echo "╔══════════════════════════════════════════════════════╗"; \
		echo "║                      RAG — Help                      ║"; \
		echo "╚══════════════════════════════════════════════════════╝"; \
		echo ""; \
		echo "  1) ⚙️  Project commands"; \
		echo "  2) 🔎 RAG CLI commands"; \
		echo "  3) 🚀 Quick start"; \
		echo "  q) ❌ Quit"; \
		echo ""; \
		printf "Choose an option (1/2/3/q): "; \
		read choice || break; \
		case $$choice in \
			1) \
				echo ""; \
				echo "══════════════ RAG — Make Commands ══════════════"; \
				echo ""; \
				echo "⚙️  PROJECT SETUP"; \
				echo ""; \
				echo "📦 make install"; \
				echo "   Install uv and sync project dependencies."; \
				echo ""; \
				echo "▶️  make run"; \
				echo "   Run the RAG application."; \
				echo ""; \
				echo "   Example:"; \
				echo '   make run ARGS="answer \"How is LoRA configured?\" --k 5"'; \
				echo ""; \
				echo "🐞 make debug"; \
				echo "   Run with Python's pdb debugger."; \
				echo ""; \
				echo "🧪 make tests"; \
				echo "   Run all automated project tests."; \
				echo ""; \
				echo "🌐 make docs"; \
				echo "   Generate the documentation website (with Docsify)"; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "🧪 CODE QUALITY"; \
				echo ""; \
				echo "✅ make lint"; \
				echo "   Run flake8 and mypy."; \
				echo ""; \
				echo "🧠 make lint-strict"; \
				echo "   Run strict code checks."; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "🧹 CLEANING"; \
				echo ""; \
				echo "🧹 make clean"; \
				echo "   Remove cache files."; \
				echo ""; \
				echo "🗑️  make reset-index"; \
				echo "   Remove the generated retrieval index."; \
				echo ""; \
				echo "💣 make fclean"; \
				echo "   Remove caches, outputs and virtual environment."; \
				echo ""; \
				echo "🔁 make re"; \
				echo "   Clean and reinstall the project."; \
				echo ""; \
				;; \
			2) \
				echo ""; \
				echo "══════════════ RAG CLI Commands ════════════════"; \
				echo ""; \
				echo "All CLI commands follow:"; \
				echo "  uv run python -m src <command> [options]"; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "📚 INDEX — Build the searchable codebase index"; \
				echo ""; \
				echo "  index --max_chunk_size <int>"; \
				echo ""; \
				echo "  Optional arguments:"; \
				echo "    --root_path <path>       Default: data/raw"; \
				echo "    --output_path <path>     Default: data/processed/"; \
				echo ""; \
				echo "  Reads source files, creates chunks and builds"; \
				echo "  the BM25 retrieval index."; \
				echo ""; \
				echo "  Example:"; \
				echo "  uv run python -m src index --max_chunk_size 2000"; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "🔎 SEARCH — Search a single question"; \
				echo ""; \
				echo "  search <query> --k <int>"; \
				echo ""; \
				echo "  Optional arguments:"; \
				echo "    --index_path <path>      Default: data/processed"; \
				echo ""; \
				echo "  Retrieves the top-k relevant source chunks."; \
				echo ""; \
				echo "  Example:"; \
				echo '  uv run python -m src search "How is LoRA configured?" --k 5'; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "💬 ANSWER — Answer a single question"; \
				echo ""; \
				echo "  answer <query> --k <int>"; \
				echo ""; \
				echo "  Optional arguments:"; \
				echo "    --index_path <path>      Default: data/processed"; \
				echo "    --model_name <name>      Default: Qwen/Qwen3-0.6B"; \
				echo ""; \
				echo "  Retrieves relevant sources and generates"; \
				echo "  an answer using the Qwen language model."; \
				echo ""; \
				echo "  Example:"; \
				echo '  uv run python -m src answer "How is LoRA configured?" --k 5'; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "📋 SEARCH DATASET — Search multiple questions"; \
				echo "   (To be implemented)"; \
				echo ""; \
				echo "  search_dataset --dataset_path <path> --k <int>"; \
				echo "                 --save_directory <dir>"; \
				echo ""; \
				echo "  Runs retrieval over a JSON dataset and saves"; \
				echo "  StudentSearchResults."; \
				echo ""; \
				echo "  Example:"; \
				echo "  uv run python -m src search_dataset \\"; \
				echo "    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \\"; \
				echo "    --k 10 \\"; \
				echo "    --save_directory data/output/search_results/UnansweredQuestions"; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "🤖 ANSWER DATASET — Generate dataset answers"; \
				echo "   (To be implemented)"; \
				echo ""; \
				echo "  answer_dataset --student_search_results_path <path>"; \
				echo "                 --save_directory <dir>"; \
				echo ""; \
				echo "  Generates answers from previously saved"; \
				echo "  StudentSearchResults using Qwen."; \
				echo ""; \
				echo "  Example:"; \
				echo "  uv run python -m src answer_dataset \\"; \
				echo "    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \\"; \
				echo "    --save_directory data/output/search_results_and_answer/UnansweredQuestions"; \
				echo ""; \
				echo "────────────────────────────────────────────────"; \
				echo ""; \
				echo "📊 EVALUATE — Measure retrieval quality"; \
				echo "   (To be implemented)"; \
				echo ""; \
				echo "  evaluate --student_search_results_path <path>"; \
				echo "           --dataset_path <path>"; \
				echo ""; \
				echo "  Calculates recall@k by comparing retrieved"; \
				echo "  sources against ground-truth source ranges."; \
				echo ""; \
				echo "  Example:"; \
				echo "  uv run python -m src evaluate \\"; \
				echo "    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \\"; \
				echo "    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json"; \
				echo ""; \
				;; \
			3) \
				echo ""; \
				echo "═════════════════ Quick Start ═════════════════"; \
				echo ""; \
				echo "1. Install dependencies:"; \
				echo "   make install"; \
				echo ""; \
				echo "2. Build the index:"; \
				echo "   uv run python -m src index --max_chunk_size 2000"; \
				echo ""; \
				echo "3. Search the codebase:"; \
				echo '   uv run python -m src search "your question" --k 5'; \
				echo ""; \
				echo "4. Generate an answer:"; \
				echo '   uv run python -m src answer "your question" --k 5'; \
				echo ""; \
				echo "5. Run automated tests:"; \
				echo "   make tests"; \
				echo ""; \
				;; \
			q|Q|quit|QUIT) \
				echo ""; \
				echo "Bye!"; \
				break; \
				;; \
			*) \
				echo ""; \
				echo "❌ Invalid option."; \
				continue; \
				;; \
		esac; \
		while true; do \
			echo ""; \
			echo "────────────────────────────────────────────────"; \
			printf "Choose an option (back/quit): "; \
			read navigation || exit 0; \
			case $$navigation in \
				b|B|back|BACK) \
					break; \
					;; \
				q|Q|quit|QUIT) \
					echo ""; \
					echo "Bye!"; \
					exit 0; \
					;; \
				*) \
					echo "❌ Invalid option. Type 'back' or 'quit'."; \
					;; \
			esac; \
		done; \
	done

re: fclean install

.PHONY: all install run debug help lint lint-strict \
	    reset-index clean fclean re tests docs
