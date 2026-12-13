# DRONE-MAP — Pitch

**10 slides. For a 15-minute pre-seed meeting.**
**Format:** one slide = one `##` section.

---

## Slide 1 — Title

**DRONE-MAP**

Perception for Indian delivery drones.

Vivek Reddy · Hyderabad / Taiwan · vvvvvivekkk@github · linkedin.com/in/vivekreddyaleti

---

## Slide 2 — The problem

Indian drone delivery is already live: Skye Air has processed 3.6M+ deliveries in Gurugram. Garuda Aerospace is targeting 400 districts. TSAW, TechEagle, Vecros are scaling now.

**But their drones can't see the environment they fly in.**

- GPS is accurate to ~5m — too coarse for a safe package drop.
- Indian rooftops are chaos: water tanks, laundry, satellite dishes, tarpaulins.
- Low-altitude urban flight means dodging power lines, auto-rickshaws, two-wheelers.
- Western datasets (COCO, KITTI, UAVid) don't contain Indian semantics.
- Collecting real labeled flight data costs thousands of flight-hours no startup can afford.

Result: every delivery operator is stuck using human spotters or manual landing override.

---

## Slide 3 — Our product

A perception module they drop into their existing drone stack.

Three things ship:

1. **Procedurally-generated Indian urban scene data** — 10K-1M labeled synthetic images per city pack.
2. **Pre-trained perception models** — YOLO11-based, exported to ONNX/TensorRT, 30+ FPS on Jetson Orin Nano.
3. **MAVLink-native Python SDK** — on-device, publishes `LANDING_TARGET` directly to PX4/ArduPilot flight controllers.

No new hardware. No full-stack platform. Just the perception layer, done well for India.

---

## Slide 4 — Why now

- **India drone market:** USD 1.39B projected by 2030, 900+ startups, 40,000+ deployed drones.
- **India agri-drone market:** USD 183M (2025) → USD 697M (2031), 24.7% CAGR.
- **Government push:** Namo Drone Didi (80% subsidy), DGCA approvals accelerating.
- **Compute inflection:** Jetson Orin Nano (~₹25,000) now runs modern perception at edge.
- **Capability inflection:** Blender Python + YOLO11 + ONNX let a small team ship what took 50 ML engineers five years ago.
- **CropCraft (Nov 2025)** showed sim-to-real on agricultural plants hits ~10% mIoU gap. We're porting that recipe to Indian delivery urban scenes.

Window is 18-36 months before NVIDIA Cosmos / Project AirSim / Parallel Domain land India-specific offerings.

---

## Slide 5 — Business model

B2B SaaS with licensing + on-prem tiers.

| Tier | Price (INR) | Includes |
|---|---|---|
| Starter | ₹2 lakh / mo | 1 city pack, pre-trained model, SDK |
| Growth | ₹8 lakh / mo | + obstacle model, custom city pack, SLA |
| Enterprise | ₹30+ lakh / yr | + bespoke training on customer footage, on-prem |

One-time dataset licenses: ₹5–15 lakh per 100K labeled images.

**Unit economics**: software gross margin, deployment cost ~₹50K per customer onboard. LTV / CAC at ~8:1 projected after year 2.

---

## Slide 6 — ICP + first 5 customers

| # | Name | Status | Fit | Target ACV |
|---|---|---|---|---|
| 1 | Skye Air Mobility | Live Gurugram, $9M Series B (Mar 2026) | 10/10 | ₹30–60 lakh/yr |
| 2 | Garuda Aerospace | Chennai, 400-district plan | 9/10 | ₹30–60 lakh/yr |
| 3 | TSAW Drones | Delivery-focused, lean team | 8/10 | ₹15–30 lakh/yr |
| 4 | TechEagle | Hub-spoke medical delivery | 8/10 | ₹15–30 lakh/yr |
| 5 | Vecros | Surveillance → delivery crossover | 7/10 | ₹10–20 lakh/yr |

Target: 3 paying logos by end of 2027, ₹1 crore ARR exit of year 2.

---

## Slide 7 — Why us

- **Vivek Reddy** — B.Tech AI final year (Anurag Hyderabad, 8.2 CGPA), AI Engineer at minto.ai, built CropCraft-style procedural generator for agri drones, UAV coursework at CCU Taiwan on DJI Tello. Deep India + Taiwan network.
- **Sibling project** [agri-sync](https://github.com/vvvvvivekkk/agri-sync) ships the same pipeline to agricultural drones — cross-sell and technical credibility built in.
- **Research anchor** — workshop paper in flight on sim-to-real for Indian landing zones. Academic credibility separates us from "yet another ML startup".

Hiring plan: first full-time ML engineer Q4 2027 after pilot revenue. Advisors to be added from IIT CS faculty + one drone-ops operator.

---

## Slide 8 — The moat

Four layers, strongest first:

1. **India-specific scene semantics** — Our generator encodes Sintex blue tanks, terracotta rooftops, dust, monsoon haze, cross-city wires, auto-rickshaws. Western competitors cannot replicate without 18+ months in-country.
2. **Real benchmark data** — Customer footage under NDA becomes our evaluation moat. Compounds per customer.
3. **Edge-deployment specialization** — Jetson Orin optimization. Western synthetic-data vendors sell datasets, not deployable models.
4. **Depth of integration** — SDK + MAVLink + gRPC. Switching cost for customer, defensibility for us.

---

## Slide 9 — Traction and ask

**Today (Dec 2026):**
- Open-source procedural generator (Blender + Python) shipping on GitHub.
- Multi-city scene packs (Delhi, Hyderabad, Chennai).
- FastAPI inference service, Python SDK with MAVLink bridge.
- Public benchmark harness.
- First dataset `v0.1` rendering in Q1.

**Raising:** $250K–$500K pre-seed.

**Deployment:**
- 1 ML engineer hire (Q4 2027)
- Jetson Orin + DJI Mavic 3 test rig (₹15 lakh capex)
- 18 months runway to 3 paying logos
- Workshop paper publication (IROS/ICRA 2027)

**Milestones per $250K:**
- M1 (3 mo): 1 pilot LOI signed
- M2 (6 mo): pilot deployment + sim-to-real benchmark <20%
- M3 (9 mo): first paid contract
- M4 (12 mo): $120K ARR, seed round opened

---

## Slide 10 — Contact

Vivek Reddy

LinkedIn — linkedin.com/in/vivekreddyaleti
GitHub — github.com/vvvvvivekkk
Phone — +91 9346375528
Email — [inbound via LinkedIn preferred]

Repo — https://github.com/vvvvvivekkk/DRONE-MAP
Product doc — docs/PRODUCT.md
Architecture — docs/ARCHITECTURE.md

---

## Appendix — commonly-asked

**Q: Why not just use NVIDIA Cosmos or Project AirSim?**
A: Platforms. They require a serious ML team to productize. Indian drone-ops teams want a drop-in SDK. We're the layer between a $5K/mo platform contract and a working on-device model.

**Q: Why not build your own drone?**
A: Hardware is a capital trap. The drones exist. The perception doesn't. We solve the latter.

**Q: What stops Skye Air from building this in-house?**
A: Opportunity cost. Their engineers are optimizing BVLOS routes and ground logistics. Perception is a 2-person-year rabbit hole they'd rather license.

**Q: What about regulation?**
A: We're perception software. We don't fly anything. No DGCA permit required for the software itself. We help customers pass their own DGCA safety case with better perception.

**Q: What if sim-to-real doesn't close?**
A: Layered mitigation — (1) hybrid training on mixed synthetic+real, (2) diffusion-based post-processing (Cosmos Transfer), (3) customer-specific fine-tuning on their footage. Even a 20% gap is useful to customers if it still beats their status quo (humans in the loop).
