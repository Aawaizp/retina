import { clock, money } from "./lib/day.js";

const labels = {
  PURCHASE: "Picked up",
  SUBSTITUTE: "Substituted",
  SKIP: "Skipped",
  STOCKOUT: "Out of stock",
};

export default function ShopperTimeline({ trip, now, day, onClose }) {
  const paid = trip.paidAt != null && trip.paidAt <= now;
  const actions = trip.events.filter((event) => event.t <= now && labels[event.event]);
  const list = trip.shoppingList || [];
  const source = trip.plannerProvider || (trip.listBrain === "student" ? "Local student" : "Store rules");

  return (
    <section className="min-w-0" aria-label="Shopper timeline">
      <header className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-semibold">{trip.shopperName || `Shopper #${trip.shopper}`}</h2>
        <button type="button" onClick={onClose} className="text-xs font-semibold underline">Stop following</button>
      </header>
      <div className="mt-2 max-h-[min(40vh,20rem)] overflow-auto pr-1">
        <h3 className="font-semibold">Needed <span className="font-normal opacity-75">· {source}</span></h3>
        {list.length ? (
          <ul className="mt-1 list-inside list-disc">
            {list.map((item) => <li key={item.product}>{item.name} ×{item.quantity}</li>)}
          </ul>
        ) : <p>No shopping list recorded.</p>}
        <h3 className="mt-3 font-semibold">At the shelves</h3>
        {actions.length ? (
          <ol className="mt-1 space-y-1">
            {actions.map((event, i) => (
              <li key={i}>
                <span className="opacity-75">{clock(event.t)} · {labels[event.event]}</span>{" "}
                {event.event === "PURCHASE" ? `${day.pname(event.product)} ×${event.qty}`
                  : day.describe(event)}
              </li>
            ))}
          </ol>
        ) : <p>Walking to the first shelf.</p>}
        {paid && <div className="mt-3 border-t border-current/20 pt-2">
          <h3 className="font-semibold">Paid {money(trip.total)} <span className="font-normal opacity-75">· {clock(trip.paidAt)}</span></h3>
          <ul className="mt-1 space-y-1">
            {trip.paidLines.map((line) => (
              <li key={line.product}>{line.name || day.pname(line.product)} ×{line.qty} · {money(line.price * line.qty)}</li>
            ))}
          </ul>
          {trip.receiptId && <p className="mt-2 break-all">Receipt ID <code>{trip.receiptId}</code></p>}
        </div>}
      </div>
    </section>
  );
}
