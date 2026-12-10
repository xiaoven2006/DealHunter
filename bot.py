"""
Discord Deal-Hunter Bot

A Discord bot that searches for discounted products across multiple US retailers
(Best Buy, Nordstrom Rack, Walmart) via the Scavio API, then asks an LLM
(via OpenRouter) to pick and explain the best deal.

Usage:
    /deal <query>

Requires a .env file with:
    DISCORD_TOKEN   - Discord bot token
    SCAVIO_KEY      - Scavio API key
    OPENROUTER_KEY  - OpenRouter API key
"""

import asyncio
import json
import os

import discord
from discord import app_commands
from dotenv import load_dotenv
from openai import OpenAI  # OpenAI SDK, reused for the OpenRouter endpoint
from scavio import ScavioClient

load_dotenv()

# --- Configuration -----------------------------------------------------------

TOKEN = os.getenv("DISCORD_TOKEN")
SCAVIO_KEY = os.getenv("SCAVIO_KEY")
OPENROUTER_KEY = os.getenv("OPENROUTER_KEY")

if not SCAVIO_KEY or not OPENROUTER_KEY:
    raise ValueError("Missing SCAVIO_KEY or OPENROUTER_KEY in .env")

# Model exposed through OpenRouter. Any OpenAI-compatible model ID works here.
MODEL = "google/gemma-3-27b-it"

# --- Clients -----------------------------------------------------------------

# Scavio: unified client for retailer product search.
scavio = ScavioClient(api_key=SCAVIO_KEY)

# OpenRouter exposes an OpenAI-compatible API, so we reuse the official SDK
# and only override the base URL.
openrouter_client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=OPENROUTER_KEY,
)

# --- Retailer adapters -------------------------------------------------------
# Each adapter normalises its own response shape into a common dict:
#   { store, name, price, regular_price, savings_percent, url }
# Every adapter is wrapped in try/except so a single failing retailer does not
# take down the whole search.


def search_best_buy(query):
    """Search Best Buy for products that are currently on sale."""
    try:
        res = scavio.best_buy.search(query, filters={"on_sale": True})
        products = res["data"]["products"]
        results = []
        for p in products[:3]:
            results.append({
                "store": "Best Buy",
                "name": p["name"],
                "price": p["price"],
                "regular_price": p["regular_price"],
                "savings_percent": p.get("savings_percent"),
                "url": f"https://www.bestbuy.com/site/{p['sku']}.p",
            })
        return results
    except Exception as e:
        print(f"[Best Buy] Error: {e}")
        return []


def search_nordstrom_rack(query):
    """Search Nordstrom Rack, sorted by largest percentage discount."""
    try:
        res = scavio.nordstrom_rack.search(query, sort="percent_off")
        products = res["data"]["products"]
        results = []
        for p in products[:3]:
            # Nordstrom Rack returns price ranges; we take the lower bound
            # so the comparison with other stores stays meaningful.
            price = p.get("price")
            if not price and p.get("clearance_price_range"):
                price = p["clearance_price_range"].get("min")

            original = None
            if p.get("original_price_range"):
                original = p["original_price_range"].get("min")

            results.append({
                "store": "Nordstrom Rack",
                "name": f"{p['brand']} - {p['name']}",
                "price": price,
                "regular_price": original,
                "savings_percent": p.get("promotion_percent_off"),
                "url": f"https://www.nordstromrack.com/shop/product/{p['style_id']}",
            })
        return results
    except Exception as e:
        print(f"[Nordstrom Rack] Error: {e}")
        return []


def search_walmart(query):
    """Search Walmart's US storefront."""
    try:
        res = scavio.walmart.search(query, domain="com")
        products = res["data"]["products"]
        results = []
        for p in products[:3]:
            # Different Walmart endpoints use different field names for the
            # same concept, hence the fallback chain.
            results.append({
                "store": "Walmart",
                "name": p.get("name", p.get("title", "Unknown Product")),
                "price": p.get("price"),
                "regular_price": p.get("was_price"),
                "savings_percent": p.get("savings_percent"),
                "url": p.get("url", ""),
            })
        return results
    except Exception as e:
        print(f"[Walmart] Error: {e}")
        return []


# --- Aggregation & LLM analysis ---------------------------------------------


def find_deals(query):
    """Query every supported retailer and return a flat list of offers."""
    all_results = []
    all_results.extend(search_best_buy(query))
    all_results.extend(search_nordstrom_rack(query))
    all_results.extend(search_walmart(query))
    return all_results


def analyze_deals(query, all_results):
    """Ask the LLM to pick the best offer and justify it in 2-3 sentences."""
    data_for_llm = json.dumps(all_results, ensure_ascii=False, indent=2)

    prompt = f"""
The user searched for: "{query}"

Offers:
{data_for_llm}

Pick the best deal.
Explain in 2-3 sentences.
"""

    completion = openrouter_client.chat.completions.create(
        model=MODEL,
        messages=[
            {
                "role": "system",
                "content": "You are a deal hunting assistant.",
            },
            {"role": "user", "content": prompt},
        ],
    )
    return completion.choices[0].message.content


# --- Discord bot -------------------------------------------------------------

intents = discord.Intents.default()
discord_client = discord.Client(intents=intents)
tree = app_commands.CommandTree(discord_client)


@discord_client.event
async def on_ready():
    # Sync slash commands on startup so Discord picks up new/changed ones.
    await tree.sync()
    print(f"Logged in as {discord_client.user}")


@tree.command(name="deal", description="Find the best deals for a product")
async def deal(interaction: discord.Interaction, query: str):
    # Defer immediately: retailer + LLM calls can easily exceed Discord's
    # 3-second response window.
    await interaction.response.defer()

    try:
        # Network I/O is blocking, so run it off the event loop.
        results = await asyncio.to_thread(find_deals, query)

        if not results:
            await interaction.followup.send("❌ No deals found.")
            return

        # LLM analysis is optional: if OpenRouter is rate-limited or down,
        # we still show the raw offers instead of failing the command.
        try:
            advice = await asyncio.to_thread(analyze_deals, query, results)
        except Exception as e:
            print(f"OpenRouter error: {e}")
            advice = (
                "⚠️ AI analysis is temporarily unavailable "
                "(OpenRouter limit or provider error)."
            )

        # Build the response message.
        msg = f"🔎 Search: {query}\n\n"
        for item in results[:5]:
            msg += (
                f"🏪 {item.get('store', 'Unknown store')}\n"
                f"📦 {item.get('name', 'Unknown product')}\n"
                f"💲 {item.get('price', 'N/A')}\n"
                f"🔗 {item.get('url', '')}\n\n"
            )
        msg += f"🤖 Analysis:\n{advice}"

        # Discord messages cap at 2000 characters; leave headroom.
        if len(msg) > 1900:
            msg = msg[:1900] + "\n\n..."

        await interaction.followup.send(msg)

    except Exception as e:
        # Log the full traceback for debugging; only the message goes to the user.
        import traceback
        traceback.print_exc()
        await interaction.followup.send(f"❌ Error: {e}")


if __name__ == "__main__":
    discord_client.run(TOKEN)