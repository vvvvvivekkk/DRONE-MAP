# DRONE-MAP — Engineering Roadmap

**Companion to [PRODUCT.md](PRODUCT.md).** Product = who + why. This doc = what engineers build when.

---

## Quarter 1 (Jan–Mar 2027) — MVP data pipeline

**Goal:** a reproducible pipeline that renders 10,000 labeled urban scenes end-to-end, trains a baseline YOLO11n, and serves it behind the API locally.

- [ ] Run shipped scaffold end-to-end on Vivek's RTX 4060
- [ ] Replace placeholder building/rooftop shapes with 3 free Sketchfab building models
- [ ] Add 2–3 real water-tank and AC-unit 3D models
- [ ] Generate first 10K dataset (`v0.1`)
- [ ] Train YOLO11n baseline on `v0.1`
- [ ] Export ONNX, bring up docker-compose inference stack
- [ ] Capture first 200 real images (Tello + CCU + Hyderabad)
- [ ] Measure first sim-to-real gap number — ship it in a blog post

**Exit criteria:** sim-to-real mAP50 gap < 30%. If we can't get under 30%, something's broken in the pipeline; fix before Q2.

## Quarter 2 (Apr–Jun 2027) — First pilot conversation

**Goal:** have working perception that a real drone operator wants to test.

- [ ] Shrink sim-to-real gap to < 20% via domain randomization
- [ ] Add 5+ scene variants (Delhi rooftop, Hyderabad rooftop, coastal, slum, suburban)
- [ ] First workshop paper submitted (IROS 2027, ICRA Late Breaking, or CVPR-W)
- [ ] Cold outreach to Skye Air, Garuda, TSAW engineering leads
- [ ] Demo video: "give us a drone photo, we return landing zones"
- [ ] Jetson Orin Nano port validated on real hardware

**Exit criteria:** one signed LOI (Letter of Intent) for a pilot.

## Quarter 3 (Jul–Sep 2027) — Pilot deployment

**Goal:** first drone operator runs our model on at least one route.

- [ ] Sign and deliver pilot
- [ ] On-site integration with customer MAVLink stack
- [ ] First real-world benchmark: how often does the model's safe-zone pick agree with human pilot's pick?
- [ ] Add obstacle detection class (power lines)
- [ ] Open-source `v0.1` dataset on HuggingFace for academic reach
- [ ] 2nd workshop paper (counter-UAS workshop or domain-adaptation workshop)

**Exit criteria:** pilot reports >85% safe-zone agreement with human pilots.

## Quarter 4 (Oct–Dec 2027) — Convert to paid, start raising

**Goal:** first paid customer; begin pre-seed/seed fundraise.

- [ ] Starter-tier contract signed (₹2 lakh/mo or equivalent)
- [ ] 2nd and 3rd pilot kicked off
- [ ] Hire first ML engineer (perception) — target IIT/IIIT grad with CV background
- [ ] Pre-seed raise: $250K–$500K from angel network
- [ ] `v0.2` dataset with multispectral channels (NIR for agri cross-sell)

**Exit criteria:** signed revenue + funded runway through Q4 2028.

---

## Beyond 2027

### Year 2 — Multi-vertical

- Agri scene pack (via sibling [agri-sync](https://github.com/vvvvvivekkk/agri-sync))
- Warehouse / industrial inspection scene pack
- Solar-farm inspection scene pack
- Marketplace launch (customers buy scene packs à la carte)
- Cloud inference at scale (multi-tenant, metered billing)

### Year 3 — Full physical AI stack

- Depth + semantic segmentation head (not just detection)
- Diffusion-augmented photorealism (Cosmos-style) over Blender output
- Multi-modal (RGB + LWIR thermal)
- On-device foundation model (DroneMap-FM: small, fine-tuneable per customer)

---

## Anti-roadmap (things we will NOT build)

- A UI for the drone operator — they have their own GCS (ground control station)
- A full-autonomy flight stack — we are a perception module
- A hardware product
- A consumer drone app
- Agri *as the main focus* (it's the FYP track + cross-sell, not the startup)
