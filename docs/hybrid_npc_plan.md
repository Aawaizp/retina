# LLM trip planner + live student NPC brain

## How one store day runs

1. The store traffic profile selects the shoppers and their arrival times. Each simulated shopper is weighted to represent about ten visitors in aggregate totals; its receipt remains one synthetic receipt.
2. RETINA prepares catalog products and local fallback lists. It gives the first small Groq or Gemini batch up to ten seconds before the store clock starts, then lets later plans arrive in the background. The LLM receives fictional shopper profiles, household needs, recent trips, candidate product names, prices, and required items.
3. The LLM returns short shopping lists containing only supplied product IDs and quantities. RETINA validates every item against each shopper's catalog and keeps required household items. Optional products are removed from a list if they exceed its trip size or starting budget. A returned plan updates shoppers who have not entered yet; shoppers already in the store keep moving with their local fallback list.
4. The trained local student model handles live aisle choices, shelf product choices, browsing, and substitutions. It sees the shelf and budget as they are at that moment. No LLM call occurs during an NPC's trip, and shoppers never wait for a cloud response.
5. The store simulation enforces walking paths, current inventory, budgets, checkout queues, payment, and receipt creation. A receipt row is written only after checkout.

## Request limits and fallback behavior

- Watch Live shows at most 12 simulated shoppers in one day. Generate ZIP uses up to 60 shoppers per day, with two sampled shoppers offered to Gemini. Cloud plans are requested in batches of two; no request is made for each shelf action.
- The cloud planner uses a 30-second request timeout and does not retry rate-limit responses. If a request fails, the trained local list student is used when installed; otherwise RETINA keeps essential household needs and chooses from the supplied store catalog. Shoppers still enter the store.
- If the trained shelf student is unavailable, RETINA uses its local store rules. The Data Studio does not silently fall back to remote LLM shelf calls.
- The LLM never invents a product for the receipt. Each selected ID must exist in the store's current candidate catalog. The store checks live stock and budget again before applying the shopper's choice.
- Groq/Gemini responses may vary between runs even when the traffic seed is unchanged. The seed controls simulator draws; it does not force the hosted model to repeat the same shopping list.

## What this means for synthetic data

The NPC brain selects needs and makes live product choices. The simulator supplies the store environment and records the resulting transaction. This split keeps receipts executable and consistent: only products actually taken from available inventory and paid for at checkout reach the sales tables. Generated receipts are synthetic and are not actual retailer records.

The current student model learns from historical synthetic teacher decisions and store signals. Its agreement with its teacher measures imitation of that teacher, not whether either model matches a specific retailer's customers. Validate results against independent receipt, visitor-count, and product-catalog data when those are available. See the [FoodAPS comparison](../data/reference/foodaps/retina_supercenter_benchmark.md) for the current public-data reference and its limits.
