# CouponBench

CouponBench records original digital instrument receipts from small passive demonstration circuit coupons. The source detector image and the separately supplied acquisition mask remain available for reproducible review.

Open C-9 or import same-grid receipt images. **Resistor coupon ledger** reads four resistor codes using the instrument's ohms-per-code setting. It records the chosen prewired seat and the registered receipt positions. **Meter under load** opens an actual saved coupon ledger while inspecting a separately captured test receipt. Field roles distinguish the switch seat, test current, coupon voltage drop, and measured load voltage before and after the diagnostic probe is plugged in. The red byte of each prescribed position is an instrument code. General image brightness is available separately. **Native meter code row** keeps original missing points explicit. Coupon finish tools measure surface stock separately.

C-9 is a procedural sample. The ordinary controls read and archive the instrument values. They don't operate connected equipment or qualify the circuit performance. Run docker compose and open http://127.0.0.1:8273/.
