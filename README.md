# Deal-Hunter Discord Bot

A Discord bot that hunts for discounts across US retailers and lets an LLM pick the best deal.

Type `/deal sony headphones` in Discord — the bot searches **Best Buy**, **Nordstrom Rack**, and **Walmart** in parallel, then asks a language model (via [OpenRouter](https://openrouter.ai)) to highlight the offer with the best price-to-discount ratio.

## How it works
Discord /deal ──► Scavio API ──► Best Buy
├──► Nordstrom Rack
└──► Walmart
│
▼
OpenRouter (LLM) ──► "Best deal is…"
## Setup

### 1. Clone and install
git clone https://github.com/<your-username>/deal-hunter-bot.git
cd deal-hunter-bot
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt