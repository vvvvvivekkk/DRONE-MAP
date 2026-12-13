# DRONE-MAP — Product Thesis

**One sentence:** We give Indian delivery-drone operators the perception layer they can't build themselves — safe landing-zone detection and obstacle avoidance trained on synthetic Indian urban scenes.

**Author:** Vivek Reddy
**Last updated:** Dec 2026
**Stage:** Pre-seed, pre-revenue. Scaffolding under active build.

---

## 1. The problem (in one paragraph)

Indian drone delivery is scaling fast — Skye Air at 3.6M+ deliveries, Garuda Aerospace planning 6,000+ fleet, TSAW, TechEagle and Vecros all live. Every one of them hits the same wall: **their drone can't see well enough to drop the package safely.** GPS is accurate to ~5m; Indian rooftops are chaos (water tanks, laundry, satellite dishes, tarpaulins, dust); street-level drops mean dodging auto-rickshaws, two-wheelers, cables and trees. Real-world labeled training data for these conditions does not exist, and collecting it means thousands of flight-hours no startup can afford. Western datasets (COCO, KITTI, UAVid) don't contain Indian urban semantics.

## 2. Our wedge

A procedural 3D scene generator tuned for Indian urban conditions, plus the perception models trained on it — productized as (a) a labeled dataset, (b) pre-trained YOLO/Segformer checkpoints, and (c) an inference API that drone operators call from the aircraft.

**Why this and not a full drone stack?** Because every serious drone-ops company already has the hardware, the flight controller, and the ground station. What they lack is a trained perception model that works in Indian conditions. We solve that one layer, deeply.

## 3. ICP — who pays us money

### Tier-1 customers (land first)

| Customer | Fit score | Why they pay | Expected ACV |
|---|---|---|---|
| **Skye Air Mobility** | 10/10 | Live operations in Gurugram, actively investing in physical AI, $9M Series B | ₹30–60 lakh/year |
| **Garuda Aerospace** | 9/10 | 400-district deployment plan; perception at scale is a bottleneck | ₹30–60 lakh/year |
| **TSAW Drones** | 8/10 | Delivery-focused, smaller team, needs off-the-shelf perception | ₹15–30 lakh/year |
| **TechEagle** | 8/10 | Dehradun/Delhi; Hub-and-spoke medical delivery | ₹15–30 lakh/year |
| **Vecros** | 7/10 | Mid-stage, surveillance → delivery crossover | ₹10–20 lakh/year |

### Tier-2 customers (expand into)

- **Agri-drone operators** (overlap with sibling [agri-sync](https://github.com/vvvvvivekkk/agri-sync) project) — Vflyx, AgriPilot.ai
- **Defense / counter-UAS primes** — Adani, L&T, Tata Advanced Systems (through their drone subsidiaries)
- **State agriculture departments** running Namo Drone Didi fleet operations

### Non-customers (explicitly won't chase)

- Consumer drone hobbyists (no budget)
- DJI direct competitors (they build their own stack)
- Western drone delivery (Zipline, Wing, Flytrex) — different regulatory regime, different urban layouts

## 4. The moat

Four layers, strongest first:

1. **India-specific scene semantics.** Our procedural generator encodes Indian urban facts — Sintex water tanks, cross-ventilated rooftops, tarp overhangs, auto-rickshaws, monsoon haze, dust, cross-country wires. Western datasets and foundation models (NVIDIA Cosmos, Project AirSim) do not. A US competitor would have to spend 18+ months in-country to replicate.
2. **Real benchmark data.** As we land customers, we get real drone footage back under NDA. That becomes our in-house evaluation benchmark no competitor can access.
3. **Edge-deployment specialization.** We ship ONNX/TensorRT models that run at 30+ FPS on Jetson Orin Nano (the sub-₹25,000 compute Indian drones actually use). Western synthetic-data vendors (Parallel Domain, Rendered.ai, Duality AI) sell datasets, not deployable models.
4. **Depth of integration.** We ship an SDK with gRPC + MAVLink support so a drone ops team can integrate in days, not quarters.

## 5. Pricing (initial)

| Tier | Price | What's included |
|---|---|---|
| **Starter** | ₹2 lakh/month | Pre-trained landing-zone model (ONNX), 10,000 sample synthetic images, Python SDK, community support |
| **Growth** | ₹8 lakh/month | Above + obstacle detection model, custom scene pack (1 city), quarterly model refresh, SLA support |
| **Enterprise** | ₹30+ lakh/year | Above + bespoke training on customer-provided real data, on-prem inference deploy, dedicated engineer, NDA |
| **One-time dataset license** | ₹5–15 lakh | 100K labeled synthetic images for customer's own ML team to train on |

Rationale: Indian B2B drone ops will NOT pay $5K/mo like a US SaaS. ₹2–8 lakh/mo lands in their existing ops software budget. Enterprise tier captures value from the ones scaling past 50 drones.

## 6. GTM (go-to-market)

**Months 0–3:**
- Ship the open-source scene generator and a sample dataset on HuggingFace/Kaggle — this becomes our funnel.
- Publish a workshop paper on sim-to-real for Indian landing zones — academic credibility.
- Cold outreach to Skye Air (CEO Ankit Kumar), Garuda Aerospace (CEO Agnishwar Jayaprakash) via LinkedIn + warm intros.

**Months 3–9:**
- Land one pilot customer. Target: Skye Air, since they're the most AI-forward and operate in a geography we can physically validate (Delhi NCR).
- Run the pilot on one delivery corridor. Measure: % reduction in failed landings, % reduction in operator override events.
- Case study → sales.

**Months 9–18:**
- Expand to 3 paying customers.
- Hire first ML engineer (perception) and first robotics engineer (deployment).
- Begin cloud inference offering for customers who don't want on-device.

**Months 18–24:**
- Raise seed round ($1–2M).
- Expand to agri track (via sibling agri-sync pipeline) — same data engine, different scene semantics.
- Open an SDK-plus-data marketplace for scene packs (vineyard, warehouse, solar farm, pipeline inspection).

## 7. 24-month roadmap

| Quarter | Milestone | What ships |
|---|---|---|
| Q1 '27 | MVP data generator | Open-source Blender + Python pipeline, 10K sample images on HuggingFace |
| Q2 '27 | Baseline model | YOLO11n landing-zone detector, ONNX export, API, docs |
| Q3 '27 | First pilot | Skye Air or Garuda pilot deployment, real-world benchmark numbers |
| Q4 '27 | Workshop paper | ICRA / IROS / CVPR-W submission on sim-to-real Indian landing zones |
| Q1 '28 | First paid customer | Starter-tier contract signed, revenue begins |
| Q2 '28 | Growth tier launch | Obstacle model + custom scene pack offering |
| Q3 '28 | Seed round | $1–2M on 3 paying logos + academic traction |
| Q4 '28 | Multi-vertical | Agri scene pack from sibling agri-sync project |

## 8. Technical bets we're making

1. **Sim-to-real gap is closable with domain randomization** (lighting, materials, poses) — CropCraft achieved ~10% gap in agri; delivery urban should land at 15–25%, closable to <10% with Cosmos-style diffusion augmentation.
2. **Jetson Orin is Good Enough** — a 15W Nano can run YOLO11n at 30 FPS on 640×640. Indian drones will standardize here.
3. **Open-source generator + proprietary scene-packs** is the right business shape — like Unreal (free engine) + marketplace (paid assets).
4. **Edge over cloud** for perception — cloud round-trip latency (~200 ms) is incompatible with 2-second approach windows.

## 9. Risks (ranked by severity)

| Risk | Severity | Mitigation |
|---|---|---|
| Sim-to-real gap doesn't close enough | High | Early: hybrid sim+real training. Fallback: domain-adaptation via diffusion. |
| Customer won't share real footage for benchmarks | Medium | Offer discount in exchange; make it part of contract. |
| A big player (NVIDIA, DJI) ships comparable product | Medium | Our India-specific moat. Western players move slow on India. |
| Indian drone regulation shifts | Medium | Keep perception model vendor-neutral; hardware-agnostic. |
| Vivek's visa / immigration constraints | Medium | Build initial team in India; use Taiwan network for research partnerships only. |
| Hiring robotics talent in India | High | Partner with IISc, IIT labs; offer equity + remote. |

## 10. What we explicitly do NOT build

- Hardware. Not drones, not cameras, not compute.
- Flight control software.
- Ground control stations / mission planning UIs.
- Full autonomy stack (we're one layer in it).
- Multi-agent coordination (fleet-scale planning).
- Customer-facing delivery apps.

Staying narrow is how we win.

---

## Appendix A — Competitive map

| Competitor | What they do | Why we beat them in India |
|---|---|---|
| Parallel Domain | AV-focused synthetic data | AV, not aerial; no India coverage |
| Rendered.ai | Generic synthetic data platform | No aerial specialization, no deployable models |
| NVIDIA Cosmos | World foundation models | Platform play; needs ML team to use; no Indian prior |
| Microsoft Project AirSim | Enterprise drone sim | $$$ enterprise; no India customer success |
| Berkeley Agri-fly / AgriNav | Academic UAV sim | Academic, not product; agri only |
| Skydio / Shield AI | Full-stack autonomy | Their own stack; won't sell perception layer |

## Appendix B — Sibling project

[agri-sync](https://github.com/vvvvvivekkk/agri-sync) shares our data pipeline. Different scene pack, same business model. Agri is easier to ship (simpler scenes, clearer CropCraft baseline) and we use it as the FYP + technical credibility piece while delivery becomes the startup.
