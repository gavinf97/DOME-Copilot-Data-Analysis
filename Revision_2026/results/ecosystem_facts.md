# Ecosystem facts register for the section "An end-to-end ecosystem for AI methods reports"

Date checked: 2026-12-21. All live checks were made on that day, the last at about 21:45 UTC. This is read-only research. No paid API was called, nobody was signed in, no file was uploaded to any service, and nothing outside this file was changed.

## 0. How to use this file

- Section 1 lists the sources and what each one is pinned to.
- Section 2 gives one line per claim group.
- Sections 3 to 13 hold one table per claim group. Every row has the claim, a status, the exact quote or value, the source with commit or branch, and the date checked.
- Section 14 lists sentences the paper can use as they stand. Section 15 lists sentences that need one named confirmation first. Section 16 lists what the paper must not say.
- Section 17 records findings for the maintainers that sit outside the paper text. Section 18 records what could not be checked.

Status words. CONFIRMED means the source says it and I read it directly. PARTLY means part of the claim is backed, and the row says which part. NOT FOUND means I looked in the places named in the row and found nothing.

Scope. The paper may name only the official DOME Registry, its built-in DOME Copilot, the IFCA DOME Copilot code, AI4EOSC, and public infrastructure that the official Registry really connects to. Nothing from any experimental deployment is used in this file.

## 1. Sources

| Short name | What it is | Pinned to |
| --- | --- | --- |
| REG-main | Official Registry code, github.com/BioComputingUP/dome-registry, branch main. Read with git show origin/main:path from a local read-only clone (no fetch, no change). | Commit 69c8bdc172043fb67631858522f75e6bccebf960, 2026-12-14 18:06:51 +0100, "AI disclaimer update". The GitHub API confirmed on 2026-12-21 that main is still this commit. |
| REG-live | The live site https://registry.dome-ml.org and its API under /api | Front end bundle main.d7a8550154dfa7aa.js. index.html Last-Modified: Fri, 18 Dec 2026 18:44:04 GMT. |
| IFCA | github.com/IFCA-Advanced-Computing/dome-copilot, default branch master | Commit e157c7b56b2ef326dd9b3523b270591ba65a3542, 2026-03-30T11:32:41Z, "feat: make the model names configurable". Still HEAD on 2026-12-21. No releases or tags. |
| EBI | EBI Search REST, https://www.ebi.ac.uk/ebisearch/ws/rest/dome-registry | Queried 2026-12-21, last at 21:30 UTC. |
| EPMC | Europe PMC REST, https://www.ebi.ac.uk/europepmc/webservices/rest | Queried 2026-12-21. |
| OBS | DOME Observatory read-only connector, observatory.dome-ml.org | Corpus statistics generated 2026-12-21T02:29:38Z, schema v1.10.0. |
| Others | identifiers.org registry API, FAIRsharing page metadata, Zenodo API, Crossref API, Hugging Face API, Docker Hub API, AI4EOSC documentation, Data Science Journal article | Each is named in its row. |

Note on the live site and main. The live front end is built from a branch that is ahead of main. The clone's branch feature/deposit-tokens adds six commits on top of main, and the live bundle contains that extra code. Every quote used for claims 1, 2 and 4 below was read on origin/main and was also found in the live bundle, so the statements hold for both. The paper should describe only what is listed in this file.

## 2. Summary by claim group

| Claim group | Status | One line |
| --- | --- | --- |
| 1 Built-in Copilot page | CONFIRMED | ORCID sign-in. Article PDF up to 50 MB plus up to 10 supplementary PDFs of 50 MB each. DOI is recommended and optional. Every DOME field is drafted. The user edits and saves a private entry flagged as AI-generated under the ORCID account. |
| 2 AI disclaimer | CONFIRMED text, PARTLY consistent with the code | Three statements on the About page. The third says the user decides when data becomes public, while the code lets only administrators publish. The text does not say where the AI runs. |
| 3 IFCA Copilot, models, GPUs | PARTLY | Models, licence, Docker image and public repository are confirmed. The V100 and T4 statement appears only in the authors' manuscript. Public AI4EOSC documents do not name the GPUs or the hosting site. The Registry's service URL sits in a private configuration file. |
| 4 AI marking, branches, states, review | CONFIRMED for marking, PARTLY for review | The AI flag and its markers are on main. Entries have two states, private and public. Manual review is stated as text on the site, and no review state or record exists in the code. |
| 5 EBI Search | CONFIRMED | Domain dome-registry, 1,279 entries, release date 28 March 2026, last modified 28 July 2026, against 1,288 public entries on the live site. |
| 6 Europe PMC in 2026 | PARTLY | The article exists (Nucleic Acids Research, online 20 Nov 2026) and says DOME Registry and bio.tools are being added, with over 44,000 new links together. Exact wording could not be captured. DOME links are not yet visible in Europe PMC. |
| 7 identifiers.org, FAIRsharing, Bioschemas, Zenodo, Observatory | CONFIRMED with caveats | All five exist and resolve. The Zenodo copy is stale (280 records, 19 Jan 2026). The Bioschemas markup carries a wrong citation link. The Observatory shows 1,190 linked papers, and some links point to the wrong entry. |
| 8 Counts and dates | CONFIRMED | 1,288 public, 76 private, 285 listed without the AI flag, 998 AI-flagged, GigaScience 62, GigaByte 2. No official release date exists. |
| 9 Five free runs a day | NOT FOUND | No daily limit in the official code, the IFCA code, or AI4EOSC documentation. |
| 10 Journals and ELIXIR funding | PARTLY | GigaScience and GigaByte (GigaScience Press) are documented. No other journal was found. The ELIXIR funding statement is confirmed in the 2024 Registry paper. |
| 11 IFCA relevance gate and settings | CONFIRMED | Prompt quoted word for word below. Identical to the vendored copy. |

## 3. Claim 1: the built-in Copilot page

Paths in this table are relative to the repository root of REG-main unless stated otherwise.

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 1.1 | The official Registry has a built-in Copilot page, linked from the navigation bar and the home page | CONFIRMED | Route "/copilot". Navigation link "Copilot". Home page button "Try Copilot". Added in commit 26c07ce "DOME Copilot 1.0" (2026-12-14 13:45 +0100). Follow-up commits d836deb (disclaimer), 3b3e0ca (supplementary option) and 69c8bdc (AI disclaimer update) are from the same day. | dome-registry-ui/src/app/app-routing.module.ts:46; navbar.component.html:36; page-intro.component.html:87-88. The strings are also in the live bundle. | 2026-12-21 |
| 1.2 | What the page tells the user | CONFIRMED | Heading: "Generate a DOME annotation from a paper". Text: "Upload the article PDF (and, ideally, its DOI). The Copilot drafts every DOME field, you review and edit the result, then save it to the registry." | dome-registry-ui/src/app/dome-copilot/dome-copilot.component.html:5-6 | 2026-12-21 |
| 1.3 | Sign-in with ORCID is needed | CONFIRMED | "Sign in to use the Copilot". "Generated annotations are saved under your ORCID account." Button text "Sign in with ORCID". The server endpoint is guarded by JwtAuthGuard. | component.html:28-30; dome-registry-ws/src/dome-copilot/dome-copilot.controller.ts:17-18 | 2026-12-21 |
| 1.4 | PDF and supplementary PDFs, with size limits | CONFIRMED | Article: "PDF only, up to 50 MB". Supplementary: "PDF only, up to {{ maxSupplementary }} files, 50 MB each", where maxSupplementary = 10. The server enforces 50 MB per file (MAX_PDF_SIZE), at most 10 supplementary files (MAX_SUPPLEMENTARY_FILES), and rejects other file types with "Only PDF files are accepted". | component.html:50, 87; component.ts:93-94; controller.ts:7, 9 and the mimetype check | 2026-12-21 |
| 1.5 | The DOI is optional | CONFIRMED | The field is labelled "DOI" with the tag "Recommended". The form only checks the pattern when a value is present (no required validator). Controller comment: "DOI is optional (recommended: it helps the Copilot fill the publication details)". | component.html:92; component.ts:110; controller.ts | 2026-12-21 |
| 1.6 | The Copilot drafts every DOME field | CONFIRMED | Quote in row 1.2. Banner text: "AI can miss details or get them wrong. Check every field against the paper before saving. Fields marked "Not found" were not extracted by the Copilot." | component.html:127 | 2026-12-21 |
| 1.7 | The user reviews, edits, saves, and can download the draft | CONFIRMED | Button "Save to registry". A "Download draft" group offers buttons "JSON" (title "Same structure as a registry entry"), "CSV" (title "One row per field") and "PDF" (title "Printable report"). | component.html:154-158, 194 | 2026-12-21 |
| 1.8 | The saved entry is private and flagged as AI-generated, under the user's ORCID | CONFIRMED | "This annotation was generated by AI". "The entry will be saved as private and flagged as AI-generated in the registry." After saving: "The annotation was saved as a private entry." The saved object is { ...sections, isAiGenerated: true }. | component.html:126-128; component.ts:343, 383 | 2026-12-21 |
| 1.9 | Waiting time shown to the user | CONFIRMED | "This usually takes a few minutes, so keep this page open." | component.html:116 | 2026-12-21 |
| 1.10 | Drafting stores nothing on the Registry side | CONFIRMED | Controller comment: "Generate a DOME annotation draft from the article PDF, optional supplementary PDFs and an optional DOI (nothing is saved)". Files are held in memory buffers and forwarded. Storage happens when the user saves, through the review service. | controller.ts:15-17; dome-copilot.service.ts | 2026-12-21 |

## 4. Claim 2: the AI disclaimer

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 2.1 | Where the disclaimer is | CONFIRMED | Section with id "ai-disclaimer" on the About page (route /about). The Copilot page links to it: "Read about our AI disclaimer to see how your uploads and extracted data are handled." | dome-registry-ui/src/app/about-page/about-page.component.html:335-367; component.html:9 of the Copilot page | 2026-12-21 |
| 2.2 | Heading and introduction | CONFIRMED | "AI Disclaimer". "The DOME Copilot uses AI to help extract DOME annotations from the documents you upload. Here is how we handle that data:" | about-page.component.html:336-339 | 2026-12-21 |
| 2.3 | Statement 1 | CONFIRMED | Box title "Extractions are stored only after you save them". Text: "An annotation extracted by the DOME Copilot is stored in the DOME Registry database only after you review it and choose to save it. We do not use any extracted data unless it has been saved. Extractions that you do not save are not kept or used by us." | about-page.component.html:343-348 | 2026-12-21 |
| 2.4 | Statement 2 | CONFIRMED | Box title "Your uploads are not used for training". Text: "The documents and data you upload are not used to train any AI or machine learning model." | about-page.component.html:352-355 | 2026-12-21 |
| 2.5 | Statement 3 | PARTLY | Box title "Saved data stays private until you publish it". Text: "Data saved to the DOME Registry remains private unless you decide to make it public." The wording matches the page. The code disagrees with it: makePublic only acts when user.roles == Role.Admin, and the Publish button shows only for users with the admin role (page-edit-modern.component.html:624-628). | about-page.component.html:360-363; dome-registry-ws/src/review/review.service.ts:956-960; dome-registry-core role enum (dome-registry-ws/src/roles/role.enum.ts) | 2026-12-21 |
| 2.6 | The disclaimer says where the AI runs and how long files are kept | NOT FOUND | The text names neither the processing service nor AI4EOSC, gives no retention period, and does not say that PDFs are deleted. The Policies page (CC BY 4.0 content licence, data controller at the University of Padua) does not mention the Copilot or AI. | about-page.component.html (whole section); policies page | 2026-12-21 |
| 2.7 | An edge case in the backend | CONFIRMED | When the Copilot output cannot be mapped to any DOME field, the backend logs the first 2,000 characters of the raw output: "Copilot output could not be mapped to DOME fields: ..." with .slice(0, 2000). So "not kept" holds for stored entries. It cannot be read as "no trace anywhere". | dome-registry-ws/src/dome-copilot/dome-copilot.service.ts:89 | 2026-12-21 |

## 5. Claim 3: IFCA Copilot, models, AI4EOSC, GPUs

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 3.1 | The Registry sends the uploaded PDFs and the DOI to a Gradio service | PARTLY | Code: Client.connect(url, { auth: [username, password] }) then app.predict('/generate_dome', [files, doi]). The url, username and password come from a configuration block "gradio" that is not in the repository (error text: "Gradio configuration (gradio.url, gradio.username, gradio.password) is missing."). The IFCA app exposes the matching interface: in ui.py the button click is bound to generate_dome, the production inputs are [pdf_input, doi], and the app is launched with auth=("admin", conf.GRADIO_PASSWORD). The target URL itself is therefore private. | REG-main: dome-registry-ws/src/dome-copilot/dome-copilot.service.ts:60, 71, 78. IFCA: dome_copilot/ui.py (btn.click, inputs = [pdf_input, doi], demo.launch(auth=...)) | 2026-12-21 |
| 3.2 | The service is hosted by IFCA/CSIC | PARTLY | The authors' manuscript lists "https://dome-copilot.ifca.es/" as Gradio DOME Copilot Access (reviewer login). The host answers HTTP 200 with a Gradio login page. Its TLS certificate names the organisation "Agencia Estatal Consejo Superior de Investigaciones Científicas" (issuer GEANT TLS RSA 1). The chain could not be validated from this machine because the intermediate certificate was missing. | Authors' manuscript source (code availability list); TLS certificate read with openssl s_client; unauthenticated GET of the login page | 2026-12-21 |
| 3.3 | The IFCA code is public and open source | CONFIRMED | Public repository, licence Apache-2.0, default branch master, created 2025-10-08, last push 2026-03-30, no releases or tags, 0 stars. | GitHub API for IFCA-Advanced-Computing/dome-copilot, HEAD e157c7b | 2026-12-21 |
| 3.4 | There is a Docker image | CONFIRMED | Repository folder docker/ holds Dockerfile (python:3.13), docker-compose.yml (image ignacioheredia/dome-copilot:latest, port mapping 5000:7860) and reverse-nginx-proxy.conf (client_max_body_size 100M, 600 s timeouts). README: "For convenience, we also provide a pre-packaged Docker container (./docker/) will all the requirements." (wording as in the source). Docker Hub image ignacioheredia/dome-copilot is public: tags latest (updated 2026-03-30T10:55Z) and test, 153 pulls. | IFCA: docker/, README.md; Docker Hub API | 2026-12-21 |
| 3.5 | Model names, exactly as in the IFCA configuration | CONFIRMED | LLM_CHAT="AI4EOSC/mistralai/Mistral-Small-3.1-24B-Instruct-2503". LLM_EMBEDDINGS="AI4EOSC/Qwen/Qwen3-Embedding-4B". LLM_ENDPOINT="https://vllm.cloud.ai4eosc.eu". The same values are the defaults in dome_copilot/conf.py. | IFCA: README.md environment section; dome_copilot/conf.py; commit e157c7b | 2026-12-21 |
| 3.6 | The two models are open-weight | CONFIRMED | Hugging Face: mistralai/Mistral-Small-3.1-24B-Instruct-2503, tag license:apache-2.0, 24.01 billion parameters, created 2025-03-11, not gated. Qwen/Qwen3-Embedding-4B, tag license:apache-2.0, 4.02 billion parameters, created 2025-06-03, not gated. | Hugging Face API, huggingface.co/api/models/<id> | 2026-12-21 |
| 3.7 | The models are served by the AI4EOSC LLM service | CONFIRMED | The endpoint host and the "AI4EOSC/" prefix of both model names point to the AI4EOSC service. AI4EOSC paper, section "Large Language Models Services system": "each resource provider deploys their own LLMs with vLLM and aggregates them with a local LiteLLM instance. Then, in turn, the platform's LiteLLM instance aggregates the different local LiteLLMs, effectively serving all provider LLMs under a single endpoint." (line-break hyphens removed). | arXiv:2512.16455, version v4 of 27 Jun 2026 (the version read). IFCA README for the endpoint. | 2026-12-21 |
| 3.8 | AI4EOSC resource providers | CONFIRMED | "The current federation includes resources from over 5 different clouds located in 5 different countries: IFCA-CSIC (Spain), IISAS (Slovakia), INCD (Portugal), Tubitak (Turkey) and PNSC (Poland)." | arXiv:2512.16455v4, section on workload management | 2026-12-21 |
| 3.9 | AI4EOSC documentation names the served models, GPUs, hosting site or limits | NOT FOUND | The how-to page for the LLM API names only the aliases "AI4EOSC/default" and "AI4EOSC/default-embeddings" ("will point always to the latest models"), requires a platform account with "Full access level", and says only "The models served have a typical token limit per call". No GPU type, hosting site or request quota is given. | https://docs.ai4eosc.eu/en/latest/howtos-genai/use/api.html. The older reference/llm.html page returns 404. | 2026-12-21 |
| 3.10 | Two NVIDIA V100 for generation and one NVIDIA T4 for embeddings | PARTLY | Appears only in the authors' DOME Copilot manuscript: "Both the embedding and the generative models are deployed within the AI4EOSC (Heredia et al. 2025) platform. Specifically, they operate as part of the AI4EOSC LLM component running on two NVIDIA V100 for the generative model and one NVIDIA T4 GPU for the embedding model." No public AI4EOSC or IFCA page repeats it. The public bioRxiv full text could not be read, so the statement is not checked against the public version. | ~/PhD_Code/dome-copilot-paper-2026/source/v3_biorxiv.txt, lines 331-337 (file name refers to a manuscript version) | 2026-12-21 |
| 3.11 | "At IFCA-CSIC" | PARTLY | The manuscript's deployment paragraph says "AI4EOSC LLM component" and names no site. IFCA (CSIC-UC), Santander, is the affiliation of the corresponding author. The AI4EOSC paper lists IFCA-CSIC as a resource provider. No public document says that these two models run on GPUs at IFCA-CSIC. | Authors' manuscript lines 12-20, 332-334; arXiv:2512.16455v4 | 2026-12-21 |
| 3.12 | Run time and compute | PARTLY | Authors' manuscript: "taking approximately four minutes per run" and "The total computational time required for the fine tuning and testing phases was 10 days, while the average inference time per manuscript is four minutes." The Registry page says only "This usually takes a few minutes". These figures come from the authors' own work and were not measured here. | Authors' manuscript lines 323-325, 336-338; component.html:116 | 2026-12-21 |

## 6. Claim 4: AI marking, branches, entry states, curator review

### 6a. How AI drafts are marked

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 4.1 | A data field marks AI entries | CONFIRMED | isAiGenerated (boolean) in the core type and both schemas. A migration script set it to false for existing entries ($set: { isAiGenerated: false }). First added in commit eecf2aa "add AiGenerated field" (2026-03-27 10:41 +0100), then 27c26dc "Aigenerated function added" (2026-03-27 16:22 +0100). | dome-registry-core/src/review.ts:29; dome-registry-ws/src/review/review.schema.ts:55; dome-registry-ws/src/review-new/new-review.schema.ts:64; dome-registry-ws/src/scripts/add-field.ts:31 | 2026-12-21 |
| 4.2 | The Copilot page sets the flag when saving | CONFIRMED | return { ...sections, isAiGenerated: true } | dome-registry-ui/src/app/dome-copilot/dome-copilot.component.ts:383 | 2026-12-21 |
| 4.3 | Result cards and the entry page show an AI icon | CONFIRMED | Icon with title "This Annotation is AI generated". | shared/review-card/review-card.component.html:7-8; page-edit-modern/page-edit-modern.component.html:34-36 (under dome-registry-ui/src/app/) | 2026-12-21 |
| 4.4 | The entry page shows a warning banner | CONFIRMED | Heading "AI-Generated Annotation". Text "This content was generated using AI" and "Verification recommended." (joined by a dash in the original). Added in commit d3bf7fd (2026-04-21). | page-edit-modern.component.html:119-126 | 2026-12-21 |
| 4.5 | AI entries show a Crossref logo and no DOME score | CONFIRMED | Crossref logo with title "Metadata fetched from Crossref" for AI-flagged entries (commit 378f5d5, 2026-04-08). The total score circle, the "Section Scores" card and the "Score" row of the result card are each wrapped in a condition that the entry is not AI-flagged (commit d117090 "remove score from AI generated annotations", 2026-04-07). | page-edit-modern.component.html:49, 87, 219-221; review-card.component.html:82 | 2026-12-21 |
| 4.6 | The search page has an AI filter | CONFIRMED | Toggle label "AI Generated", subtitle "Control access to AI Generated annotations". The API parameter isAiGenerated is inverted: it is transformed with value === "false". Observed on the live API: no parameter returns the 285 entries without the flag, isAiGenerated=false returns the 998 AI-flagged entries, isAiGenerated=true returns the 285 again. | professional-search.component.html:39, 49; dome-registry-ws/src/review/dto/list-reviews.dto.ts; live API | 2026-12-21 |
| 4.7 | AI entries are left out of the statistics | CONFIRMED | The statistics query matches { public: true, isAiGenerated: false }. Commit 1b5f823 "remove AiGenerated annotations from the statistics plots" (2026-04-07). The annotations-by-year statistic on the live API sums to 285, the entries without the flag. | dome-registry-ws/src/stat/stat.service.ts:30; live /api/stat/totalAnnotationsYear | 2026-12-21 |

### 6b. Which branch has what

Listing taken from the GitHub API on 2026-12-21 (17 branches) and matched against the local clone. "Contains" was tested with git branch -r --contains.

| Branch | Last commit | Has the AI flag (eecf2aa) | Has the built-in Copilot (26c07ce) | What it holds |
| --- | --- | --- | --- | --- |
| main | 2026-12-14, 69c8bdc | yes | yes | Official line. Everything quoted in this file. |
| feature/deposit-tokens | 2026-12-18, 8ca6233 | yes | yes | Six commits ahead of main. The live front end contains this code. Not described in this file. |
| photo_update | 2026-07-29, 75bd832 | yes | no | Older line that contains the AI flag. |
| gavinf97-patch-1 | 2026-03-08, ae19b46 | no | no | Small patch branch. |
| copilot-refresh, combined-feature-updates, dome-submission-updates, registry-news | 2026-01-26 | no | no | Site pages and repository files (code of conduct, contributing guide, citation file, teams page, news page, submission page text). The name copilot-refresh does not mean it holds the built-in Copilot. |
| Browse-page, feature/crossref-api, fix-branch, minorfrontendchange, pagination, annotated-journals, main-alb, master, master2 | 2023 to 2025 | no | no | Older work. |

### 6c. Entry states and curator review

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 4.8 | Entries have two states only | CONFIRMED | Visibility is the boolean public. Entries are created with public false. The ReviewState enum (onReview, published, submitted, accepted, inPreparation, none) is imported in the schemas and used by no field. No draft, submitted or reviewed state exists. | dome-registry-ws/src/review/review.schema.ts; review.service.ts | 2026-12-21 |
| 4.9 | Only administrators publish | CONFIRMED | makePublic acts only when user.roles == Role.Admin. The role enum has User and Admin (an org role is commented out). The Publish button shows only when user.roles includes 'admin' and the entry is private. Once public, non-admin users see read-only fields. | review.service.ts:956-960; roles/role.enum.ts; review.controller.ts:111-113; page-edit-modern.component.html:613-628 and 227-228 | 2026-12-21 |
| 4.10 | The Registry says submitted entries get manual review | PARTLY | Text exists on the site. No code step, state or record shows that a review happened. Entry page: "These submitted annotations will be subject to a rigorous manual review process, culminating in eventual publication. Published annotations will be accessible to the public but rendered immutable. Conversely, unpublished annotations will remain subject to user-driven viewing, editing, and deletion." Submission page: "Depending on the workflow, there may be automated checks or a brief curation overview before it becomes publicly available in the registry." Statistics page: "Data collection, annotation and integration in The DOME Registry is result from the efforts of expert curators, authors, and AI-assisted annotation systems." | page-edit-modern.component.html:640-650; submission-page.component.html:203-205; new-state/new-state.component.html:7-9 | 2026-12-21 |
| 4.11 | The Registry paper describes a journal review workflow | CONFIRMED | "Once submitted, the annotation is directly inserted into the DOME registry database with visibility set as private by default. The reviewers of the manuscript can access the information through a direct link to the private page. Following this, the journal's admin, responsible for reviewing, publishing, deleting, and modifying annotations within their organization, can publish the annotation after review. It is important to note that once the annotation becomes public, the owner rescinds control over it." The same paper lists three roles (regular user, organization admin, admin). The code on main has two. | Attafi et al., GigaScience 13, giae094 (PMC11633452), sections "Use Case: Scientific Journal" and user roles | 2026-12-21 |
| 4.12 | How the 998 AI-flagged entries came about | CONFIRMED | All 998 have creation times between 2026-03-27T15:39:50Z and 2026-03-27T15:39:52Z and are public. That is one bulk insert, made public at creation. No per-entry review record is visible in the data. | Live API listing with isAiGenerated=false, 2026-12-21 | 2026-12-21 |

## 7. Claim 5: EBI Search indexing and entry count

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 5.1 | EBI Search has a DOME Registry domain | CONFIRMED | id "dome-registry", name "DOME Registry", description "A database of annotations for published papers describing machine learning methods in biology." URL field "https://registry.dome-ml.org/review/". | EBI: GET https://www.ebi.ac.uk/ebisearch/ws/rest/dome-registry | 2026-12-21 |
| 5.2 | Entry count and dates | CONFIRMED | Number of entries 1279. Release date "Sat Mar 28 00:00:00 GMT 2026". Last modification date "Tue Jul 28 13:20:00 BST 2026". Index size 773 KB. | EBI, same call, 21:30 UTC | 2026-12-21 |
| 5.3 | Indexed fields and cross-references | CONFIRMED | Fields: authors, description, id, journal, title, uuid, year. Cross-references: EUROPE_PMC (europepmc/id), PMC (ncbigi/PMC) and BIOMODELS. | EBI, field list of the same call | 2026-12-21 |
| 5.4 | The index covers every public entry | NOT FOUND | The index holds 1,279 entries. The live site has 1,288 public entries. The index was last modified on 28 July 2026. | EBI against live /api/review/total | 2026-12-21 |
| 5.5 | What the Registry says about EBI Search | CONFIRMED | "DOME Registry content is indexed by EBI Search, making it discoverable through the EBI Search portal. This integration enables cross-linking between DOME entries and other EMBL-EBI resources, such as Europe PMC, by leveraging common literature sources and shared identifiers as a linker." | dome-registry-ui/src/app/integrations-standards/integrations-standards.component.html:149 (page /integrations); also in the live bundle | 2026-12-21 |

## 8. Claim 6: Europe PMC in 2026

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 6.1 | The article exists | CONFIRMED | Title "Europe PMC in 2026". Authors: Jeffryes M and 19 co-authors. Journal Nucleic Acids Research, online 2026-11-20 (advance article), article number gkag1168, DOI 10.1093/nar/gkag1168, licence CC BY 4.0. Europe PMC record PMID 43059365, no PMCID yet. | Crossref API for 10.1093/nar/gkag1168; EPMC search | 2026-12-21 |
| 6.2 | It says DOME Registry is being added as a linked resource | PARTLY | Under the sub-heading "Centralized linking system for data and software connections" (inside "Enriching the connected scholarly record to support open science"). As relayed by the fetch tool: "Using this approach, we are in the process of adding two additional linked resources, DOME Registry and Bio.tools, which will together provide over 44 000 new links." This sentence is longer than the 125-character quote limit of the tool, so it is a close relay and has not been confirmed as verbatim. | academic.oup.com/nar article page, read once with the fetch tool | 2026-12-21 |
| 6.3 | Short quotes that fit inside the tool limit | CONFIRMED | "DOME Registry is a curated database of machine learning methods in biology." "Data links to this resource give readers a structured description of an article's machine learning methodology" (partial). "Bio.tools is a registry of life-science research software, giving readers a structured description of software" (partial). "Both of these types of data links may be used by computational users, such as AI agents" (partial). | Same page and tool | 2026-12-21 |
| 6.4 | The article cites the Registry and Copilot papers | PARTLY | Reference list as relayed: [30] Attafi et al., GigaScience 2024, 13:giae094. [31] Farrell et al., "DOME Copilot: a resource to automate transparent reporting of artificial intelligence methods", bioRxiv, 24 July 2026, doi 10.64898/2026.04.16.718888. [32] Mendes et al., bio.tools, NAR 2026, 54:W4-W12. The bioRxiv API shows v1 on 2026-04-19 (earlier title "Making transparency and reproducibility for artificial intelligence methods simple") and v2 on 2026-07-24 with the title above. Europe PMC preprint record PPR1214362. | OUP page via the fetch tool; bioRxiv API; EPMC | 2026-12-21 |
| 6.5 | The 44,000 figure belongs to DOME | NOT FOUND | The figure is a combined total for DOME Registry and bio.tools ("together"), and the sentence describes work in progress. The EBI Search biotools domain holds 35,650 entries (release 2026-12-21), so most of the 44,000 is likely bio.tools. This split is my inference. Each DOME entry describes one paper, so the DOME share is probably near the number of entries. | EBI Search biotools domain; row 6.2 | 2026-12-21 |
| 6.6 | Europe PMC shows DOME links today | NOT FOUND | Across 19 sampled DOME-domain PMIDs the Europe PMC tags were only "altmetrics" and "supporting_data". The databaseLinks call for PMID 26422234 (an entry in the DOME index) and for PMC8371605 (AlphaFold 2, not in the index) returned no DOME link. This agrees with "in the process of adding". | EPMC REST search with resultType=core, and databaseLinks | 2026-12-21 |
| 6.7 | Exact paragraph wording | NOT FOUND | OUP blocks scripted download of the article page (Cloudflare check), and the fetch tool returns quotes of at most 125 characters. I did not work around either limit. A person should open https://doi.org/10.1093/nar/gkag1168 and copy the sentences that will be quoted. | n/a | 2026-12-21 |

## 9. Claim 7: identifiers.org, FAIRsharing, Bioschemas, Zenodo, Observatory

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 7.1 | identifiers.org has a dome namespace | CONFIRMED | Name "DOME Registry", prefix dome, mirId MIR:00001086, pattern ^[a-z0-9]{10}$, sample id 88n4lxv68p, created 2025-01-22, not deprecated. | registry.api.identifiers.org/restApi/namespaces/search/findByPrefix?prefix=dome | 2026-12-21 |
| 7.2 | The compact identifier resolves | CONFIRMED | https://identifiers.org/dome:5i5yt6gjy3 answers 302 to https://registry.dome-ml.org/review/5i5yt6gjy3. The Registry links https://registry.identifiers.org/registry/dome from its Integrations page. | curl -I on both URLs; integrations-standards.component.html:96-100 | 2026-12-21 |
| 7.3 | The Registry's own statement | CONFIRMED | "The persistent identifiers assigned to method entries within the DOME Registry itself are registered with Identifiers.org, allowing them to be resolved universally through its system." | integrations-standards.component.html:97 | 2026-12-21 |
| 7.4 | FAIRsharing lists the Registry | CONFIRMED | https://fairsharing.org/6198 is the record "Data, Optimization, Model and Evaluation Registry", DOI 10.25504/FAIRsharing.5d98bd, datePublished 2025-02-06, main entity https://registry.dome-ml.org. The Recommendations have a separate record, 10.25504/FAIRsharing.cf62c2, "Data, Optimization, Model and Evaluation in Machine Learning". Only page metadata could be read (the page is a JavaScript shell and the API needs sign-in). | fairsharing.org/6198 page metadata; Registry link integrations-standards.component.html:85 | 2026-12-21 |
| 7.5 | Bioschemas markup is live on entry pages | CONFIRMED | The route review/:shortid (PageEditModernComponent) inserts the JSON-LD from /api/markup/:shortid. Example https://registry.dome-ml.org/api/markup/5i5yt6gjy3: "@type": "Study", conformsTo "https://bioschemas.org/profiles/Study/0.3-DRAFT", "includedInDataset": "https://registry.dome-ml.org/#Dataset", and a "citation" of type ScholarlyArticle. | app-routing.module.ts:44; live API fetched twice on 2026-12-21 | 2026-12-21 |
| 7.6 | The markup is correct | PARTLY | In both entries re-fetched today, "citation.sameAs" holds the same two links, to doi 10.1093/nar/gkac1065 and PMID 36416266. That DOI is "MobiDB: 10 years of intrinsically disordered proteins" (NAR 51, D438-D444), not a DOME paper. The citation "@id" and "url" hold the bare DOI, and for an unpublished manuscript they hold free text ("Manuscript ID: ...; DOI not assigned yet."). | live /api/markup/5i5yt6gjy3 and /api/markup/zszyrfeu0t; Crossref | 2026-12-21 |
| 7.7 | The Registry archives its data on Zenodo (official record) | CONFIRMED | The Integrations page links https://doi.org/10.5281/zenodo.18301460. Record "DOME Registry Archived Dataset", creator "DOME, Registry" (University of Padua), licence CC BY 4.0, two versions (18301461 and 18301904, version label v2026.01.19), both created 2026-01-19, produced through the official API. The Registry's text: "The DOME Registry performs intermittent archival of the full resource data as a comprehensive dump via the APIs of both DOME and Zenodo." Cite the version DOI 10.5281/zenodo.18301904 for a fixed snapshot. | Zenodo API; integrations-standards.component.html:137-139 | 2026-12-21 |
| 7.8 | The Zenodo archive is current | NOT FOUND | The metadata file in the archive says total_records 280. That predates the 998 AI-flagged entries of 2026-03-27 and the later human entries. No newer version exists. | Zenodo record files, 2026-12-21 | 2026-12-21 |
| 7.9 | The Observatory links papers to Registry entries | CONFIRMED | The Observatory corpus (generated 2026-12-21T02:29:38Z, schema v1.10.0) holds 876,324 papers, 367,348 classified as AI/ML methods papers. The data-resource facet "dome_registry" counts 1,190 papers. Link structure in a record: resource "dome_registry", url pattern https://registry.dome-ml.org/review/<shortid>, relationship "IsReviewedBy", obtained_by "ebisearch_domain", matched_by "pmid". The data_resource tool of the connector returned an error for the slug dome_registry, so no per-year split was available. The Registry's own code and live bundle never mention the Observatory. | OBS corpus_stats; OBS get_paper for record 09690a3c-12cb-571e-afed-15483c864222 | 2026-12-21 |
| 7.10 | The Observatory links are correct | PARTLY | Record 09690a3c-12cb-571e-afed-15483c864222 is PATBox (PMID 26422234, DOI 10.1371/journal.pone.0139571). Its dome_registry link goes to entry 5i5yt6gjy3, titled "Cox process representation and inference for stochastic reaction-diffusion processes." That entry annotates DOI 10.1038/ncomms11729 and carries the wrong PMID 26422234. See section 17, finding F1. | OBS get_paper; live API; EPMC | 2026-12-21 |
| 7.11 | Other integrations listed on the official Integrations page | PARTLY | ORCID Sign-In, APICURON, Bioschemas, DOME Wizard (Data Stewardship Wizard), FAIRsharing, Identifiers.org, Matomo, LS Login, Zenodo, EBI Search, Europe PMC. Only ORCID sign-in, Bioschemas, identifiers.org, FAIRsharing, Zenodo and EBI Search were checked here. APICURON, Matomo, LS Login and the DOME Wizard were not. The Europe PMC statement ("establishes bidirectional discovery") is not visible from the Europe PMC side (row 6.6). | integrations-standards.component.html | 2026-12-21 |

## 10. Claim 8: entry counts, journal counts, dates

Counts come from the live API on 2026-12-21 (first pass at about 21:10 UTC, repeated at 21:40 UTC with the same results). Commands: GET /api/review/total, /api/review/totalprivate, /api/review/totalpub, and GET /api/review?text=&public=true&skip=0&limit=1000 with and without isAiGenerated=false (the limit parameter allows at most 1000).

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 8.1 | Totals | CONFIRMED | Public entries 1288. Private entries 76. All entries 1364 (the endpoint named totalpub returns all entries). | REG-live /api/review/total, /totalprivate, /totalpub | 2026-12-21 |
| 8.2 | Split of the public entries | CONFIRMED | The default listing returns 285 entries, all with isAiGenerated false, created from 2022-09-01 to 2026-03-07. The listing with isAiGenerated=false returns 998 entries, all with isAiGenerated true. The two lists share no entry. Their union is 1,283. Five public entries (1,288 minus 1,283) appear in neither list. | REG-live listing | 2026-12-21 |
| 8.3 | Human-annotated entries by creation date | CONFIRMED | 157 entries were created on 2022-09-01 (first at 15:16:05Z), 1 in December 2022, then 3 in 2023, 64 in 2024, 59 in 2025 and 1 in 2026. | REG-live listing, field created | 2026-12-21 |
| 8.4 | GigaScience and GigaByte in the live listing | CONFIRMED | Among the 285: journal "GigaScience" 61 (one stored as " GigaScience " with spaces) and "GigaByte (Hong Kong, China)" 2. Among the 998 AI-flagged: GigaScience 1. Totals: GigaScience 62, GigaByte 2. | REG-live listing, field publication.journal; /api/stat/totalJournalNames (non-AI entries only) | 2026-12-21 |
| 8.5 | GigaScience Press counts in a published source | CONFIRMED | "At the time of writing, there have been 55 submissions that have used this approach for assessing ML research, with the 53 from GigaScience making up 19% of the content in the DOME Registry." The first example was in March 2023. The article does not give the denominator. My arithmetic: 53 of the 280 records in the January 2026 archive is 18.9 percent, which would fit the 19%. | Edmunds et al., Data Science Journal 25(1):1, 2026, doi 10.5334/dsj-2026-001 (open access, PDF read) | 2026-12-21 |
| 8.6 | Three public entries record GigaScience manuscripts before publication | CONFIRMED | Entry zszyrfeu0t (created 2026-03-07, DOI field "Manuscript ID: GIGA-D-26-00052; DOI not assigned yet."), entry q0k9zcy8vm (created 2025-10-31, DOI field holds a manuscript number), entry 3hmz6p1eu1 (created 2025-03-15, year field "Under review"). | REG-live listing | 2026-12-21 |
| 8.7 | DOME Recommendations date | CONFIRMED | Walsh et al., Nature Methods 18(10):1122-1127, "DOME: recommendations for supervised machine learning validation in biology". Online 2021-07-27, print October 2021. | Crossref, doi 10.1038/s41592-021-01205-4 | 2026-12-21 |
| 8.8 | Registry paper date | CONFIRMED | Attafi et al., "DOME Registry: implementing community-wide recommendations for reporting supervised machine learning in biology", GigaScience 13, giae094. Received 2024-08-16, revised 2024-10-22, accepted 2024-10-27, online 2024-12-11. CITATION.cff: version 1.0.3, date-released 2024-12-11. | Crossref doi 10.1093/gigascience/giae094; PMC11633452; CITATION.cff on main | 2026-12-21 |
| 8.9 | Other dates | CONFIRMED | Code repository created 2023-07-13 (GitHub API). First AI flag commit 2026-03-27. Bulk AI entries 2026-03-27. EBI Search release 2026-03-28. Zenodo archive 2026-01-19. identifiers.org prefix created 2025-01-22. FAIRsharing record published 2025-02-06. First Copilot commit 2026-12-14. Live front end last modified 2026-12-18. | Sources named in the earlier rows | 2026-12-21 |
| 8.10 | An official release date of the Registry | NOT FOUND | No page, paper or repository file gives a launch date. The repository has no releases or tags. The earliest creation time in the database (2022-09-01) is an insertion time and may not equal the launch. | GitHub API (releases and tags); site text | 2026-12-21 |
| 8.11 | Repository and licence facts | PARTLY | Public repository, 17 branches, no releases or tags. GitHub reports the licence as NOASSERTION. README.md says "License: MIT". dome-registry-ui/LICENSE is MIT. The root LICENSE.md (commit d6e7433, 2026-01-26) says the content "specifically the curated lists of Open and Sustainable AI (OSAI) ecosystem components, is licensed under the Creative Commons Attribution 4.0 International License (CC BY 4.0)". The files disagree. | REG-main: README.md:77-79, LICENSE.md, dome-registry-ui/LICENSE; GitHub API | 2026-12-21 |

## 11. Claim 9: "5 free Copilot runs a day per person"

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 9.1 | The official Registry limits Copilot runs per user and day | NOT FOUND | The only limiter in the backend is the generic NestJS throttler, with ttl and limit read from a configuration file that is not in the repository. The Copilot endpoint carries only JwtAuthGuard. No counter, table or setting for runs per person or per day exists in the code. The live bundle contains none of the strings "per day", "5 free" or "daily limit". | REG-main: dome-registry-ws/src/app.module.ts:36-44 (ThrottlerModule with throttle.ttl and throttle.limit); dome-copilot.controller.ts:17-18; REG-live bundle searched for the three strings (0 hits) | 2026-12-21 |
| 9.2 | The IFCA service limits runs | NOT FOUND | One shared password for all users (user "admin"). No per-user logic. | IFCA: dome_copilot/ui.py | 2026-12-21 |
| 9.3 | AI4EOSC states a quota | NOT FOUND | The API how-to page states only "The models served have a typical token limit per call". | docs.ai4eosc.eu how-to page | 2026-12-21 |
| 9.4 | The limit can be tested | NOT FOUND | Testing needs an ORCID sign-in and a real upload, which this research did not do. | n/a | 2026-12-21 |
| 9.5 | A different limit exists on another branch | CONFIRMED | The branch feature/deposit-tokens (not main) holds a limit of 30 saved entries per hour per person, in a different feature. Code comment: "Most deposits one person can make in an hour", DEPOSITS_PER_HOUR = 30. Not a Copilot run limit. | Branch feature/deposit-tokens: dome-registry-ws/src/deposit-token/deposit.controller.ts:8-10, 39-41 | 2026-12-21 |

If the paper states the daily limit, the operators have to set it up first, and the sentence has to be written as the operators' policy.

## 12. Claim 10: journals at submission, ELIXIR statements

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 10.1 | A journal workflow exists in the Registry paper | CONFIRMED | "When authors submit a manuscript detailing supervised ML approaches, a journal may request the inclusion of the DOME recommendation report." Quote of the remaining workflow is in row 4.11. | Attafi et al. 2024, section "Use Case: Scientific Journal" | 2026-12-21 |
| 10.2 | GigaScience Press runs DOME inside its peer review | CONFIRMED | Abstract: "We developed a publishing workflow that integrates the DOME Data Stewardship Wizard (DOME-DSW) and DOME Registry tools into the peer review and publication process." Five steps: (1) "the editors take the DOME-ML Standards into consideration in their screening processes, only considering the manuscript for peer review if the work meets minimal standards"; (2) "GigaDB curators then invite the authors to log into the DOME Wizard (DOME-DSW) and complete a report"; (3) curators check completeness and the handling editor sends the report to peer reviewers; (4) "Following peer review, the annotation becomes public"; (5) the DOME Registry ID is cited in the published paper. It was carried out by both GigaScience and GigaByte, "the first example being in March 2023". | Edmunds et al., Data Science Journal 25(1):1, 2026, doi 10.5334/dsj-2026-001, open access, PDF read | 2026-12-21 |
| 10.3 | Same partnership described earlier | CONFIRMED | GigaScience Press BOSC 2024 abstract (Armit, Zenodo 10.5281/zenodo.12752392, 2024-07-16): partnered with the DOME Consortium "with the goal of encouraging authors to follow the DOME recommendations"; GigaDB curators scan manuscripts for ML content and check that DOME annotations for GigaScience and GigaByte manuscripts are sufficiently complete; the annotation is linked from the GigaDB dataset. | Zenodo record 10.5281/zenodo.12752392 | 2026-12-21 |
| 10.4 | A journal requires a DOME entry | NOT FOUND | The GigaScience instructions to authors mention DOME-ML only inside an example reference. The two GigaScience Press sources above say "encouraging" and "invite". One non-official page (a university library news item) says GigaScience "requires" a registry entry. It was not used and could not be confirmed. | https://academic.oup.com/gigascience/pages/instructions_to_authors (read earlier through the fetch tool) | 2026-12-21 |
| 10.5 | Other journals use DOME at submission | NOT FOUND | No other journal was found in the Registry paper, the Registry site, the Data Science Journal article, or web searches. The Registry paper lists "encouraging publishers to adopt DOME standards" as future work. | Searches on 2026-12-21 | 2026-12-21 |
| 10.6 | ELIXIR origin of DOME on the official site | CONFIRMED | About page: "DOME represents a community-driven effort, originating within the ELIXIR Machine Learning Focus Group, to improve the transparency, reproducibility, and reusability of machine learning methods applied in the life sciences and beyond." Governance page: "Its development and priorities are guided by a formal Scientific Advisory Board and continuous input from key international groups within ELIXIR, while also actively incorporating feedback from scientific publishers, industry representatives, Machine Learning specialists, and data infrastructure experts to ensure broad relevance and effectiveness." The page has sections "ELIXIR AI Ecosystem Focus Group" and "ELIXIR Data Platform". | about-page.component.html:3-10; governance.component.html:5-12, 78-106 | 2026-12-21 |
| 10.7 | ELIXIR funding statement | CONFIRMED | Registry paper: "This work was funded by ELIXIR, the research infrastructure for life science data, to F.P. and S.C.E.T." Further funders named in the same paragraph: COST Action ML4NGP (CA21160), Marie Sklodowska-Curie grant 823886 (REFRACT), Horizon Europe grants 101131096 (ELIXIR-STEERS) and 101129744 (EVERSE), NextGenerationEU projects, and the research infrastructure "ELIXIR x NextGenerationIT" IR0000010. | Attafi et al. 2024, Funding section (PMC11633452) | 2026-12-21 |
| 10.8 | A funding statement on the official site | NOT FOUND | The About, Governance and Policies pages carry no funding statement. The footer shows logos only. | REG-main UI pages | 2026-12-21 |

## 13. Claim 11 (added at the coordinator's request): IFCA relevance gate and settings

| Row | Claim | Status | Exact quote or value | Source | Checked |
| --- | --- | --- | --- | --- | --- |
| 11.1 | The gate prompt, word for word | CONFIRMED | Examine if the publication contains AI or machine learning methods. If it does return "True", if it doesn't return "False". Do not add any other comment. | IFCA: etc/v2/prompt-preprocessing.jinja at e157c7b. 153 bytes, no trailing newline, all ASCII. sha256 59daeca21ed6f8ccdcdd539de05a1138e3d5d84d301f60d6bf93e1897433b2b9. | 2026-12-21 |
| 11.2 | Origin and history of the file | CONFIRMED | Introduced in commit bfa7c775ba1bb86e2173622be781f65c164ffb5c (2026-02-16T12:37:56Z, "feat: move to V2"). The GitHub history of the path shows that one commit only, so the text is unchanged through HEAD e157c7b. | GitHub API, commits for the path | 2026-12-21 |
| 11.3 | Identical to the vendored copy | CONFIRMED | Compared with the text supplied by the coordinator: both are 153 characters and equal character for character. | Local comparison | 2026-12-21 |
| 11.4 | How the gate acts | CONFIRMED | The gate runs through the same retrieval engine (top 5 chunks retrieved for the gate prompt) and the same system prompt. response_text = str(response).lower().strip(). Only the exact reply "false" sets is_relevant to False. Code comment: "We err on the side of caution: If the LLM generated a string other than "False", we assume it is relevant". The default of use_pre is True, and the production interface hides the checkbox (the development interface shows it). | IFCA: dome_copilot/inference.py:146-159; ui.py | 2026-12-21 |
| 11.5 | Text returned when the gate says False | CONFIRMED | Every DOME section, including the publication fields, returns "Not a relevant AI or machine learning publication". The refusal check runs before the DOI branch. | IFCA: inference.py:175-181 | 2026-12-21 |
| 11.6 | Text returned when no DOI is given | CONFIRMED | "Please, provide the DOI manually." and the same sentence with PMID and PMCID in place of DOI. | IFCA: inference.py (f-string "Please, provide the {key.split('/')[1].upper()} manually.") | 2026-12-21 |
| 11.7 | Retrieval settings | CONFIRMED | similarity_top_k=5. No chunk size or overlap is set in the IFCA code. LlamaIndex defaults apply: chunk size 1024 tokens and overlap 200 (SentenceSplitter defaults at llama-index 0.14.4, the pinned version). With Docling off (the default), the PDF reader is the standard SimpleDirectoryReader reader. | IFCA: inference.py:139; llama-index==0.14.4 | 2026-12-21 |
| 11.8 | Model settings | CONFIRMED | Temperature is not set in the IFCA code. The class OpenAILike inherits the library default 0.1, and the authors' manuscript says "default hyperparameters (temperature=0.1)". context_window=25000, is_chat_model=True, is_function_calling_model=False. Embedding class OpenAILikeEmbedding. Names as in row 3.5. | IFCA: inference.py:26-35; authors' manuscript line 323-324 | 2026-12-21 |
| 11.9 | Data handling in the IFCA code | CONFIRMED | The index is built in memory for each request (VectorStoreIndex.from_documents). The code has no persist call and no storage context. Gradio normally keeps uploads in a temporary folder on the server. That is general Gradio behaviour and was not checked on the deployment. | IFCA: inference.py:106 | 2026-12-21 |
| 11.10 | The deployed service runs this exact commit and these values | NOT FOUND | The production commit and environment values cannot be seen from outside. | n/a | 2026-12-21 |

## 14. Sentences the paper can use as they stand

Each sentence is fully backed by the rows named after it.

1. The DOME Registry includes a built-in DOME Copilot page where a signed-in user uploads an article PDF, optionally with supplementary PDFs and the DOI, and receives a draft of every DOME field. (1.1 to 1.6)
2. Users sign in with ORCID, each PDF can be up to 50 MB, and up to ten supplementary PDFs can be added. (1.3, 1.4)
3. The user reviews and edits the draft, can download it as JSON, CSV or PDF, and can save it to the Registry, where it is stored as a private entry flagged as AI-generated under the user's ORCID account. (1.7, 1.8)
4. The Copilot page warns that AI can miss details or get them wrong and asks users to check every field against the paper before saving. (1.6)
5. The Registry's AI disclaimer states that an extraction is stored only after the user reviews and saves it, and that uploaded documents and data are not used to train any AI or machine learning model. (2.3, 2.4)
6. The DOME Copilot code is open source under the Apache 2.0 licence and comes with a Docker image. (3.3, 3.4)
7. The DOME Copilot retrieves the five passages of the uploaded PDFs that are most similar to each query, and generates the answers with Mistral-Small-3.1-24B-Instruct-2503, using embeddings from Qwen3-Embedding-4B. Both models are open-weight models under the Apache 2.0 licence and are served through the AI4EOSC LLM service. (3.5 to 3.7, 11.7)
8. Before answering, the Copilot asks the model whether the publication contains AI or machine learning methods. When the model replies "False", every DOME field is filled with "Not a relevant AI or machine learning publication". Any other reply is treated as relevant. (11.1, 11.4, 11.5)
9. AI-generated entries carry an isAiGenerated flag, show an icon in result lists and a banner on the entry page, display no DOME score, and are left out of the Registry statistics. (4.1 to 4.7)
10. Entries have two states, private and public, and publication is done by a Registry administrator. (4.8, 4.9)
11. EBI Search indexes the Registry as the domain dome-registry, with 1,279 entries in the snapshot of 21 December 2026 (release date 28 March 2026) and cross-references to Europe PMC and PMC. (5.1 to 5.3)
12. DOME entry identifiers are registered with identifiers.org under the prefix dome (for example dome:5i5yt6gjy3), and the Registry is listed in FAIRsharing (record 6198, DOI 10.25504/FAIRsharing.5d98bd). (7.1, 7.2, 7.4)
13. Each entry page embeds Bioschemas JSON-LD markup. (7.5)
14. A snapshot of the Registry is archived on Zenodo (DOI 10.5281/zenodo.18301460, version 10.5281/zenodo.18301904 of 19 January 2026). (7.7)
15. On 21 December 2026 the Registry reported 1,288 public entries. The public listing returns 285 entries without the AI flag and 998 AI-flagged entries. (8.1, 8.2)
16. GigaScience Press has built DOME into its peer review workflow for GigaScience and GigaByte, with the first example in March 2023 (Edmunds et al. 2026). (10.2)
17. The Registry paper describes a journal workflow in which the annotation is created as private, reviewers reach it through a direct link, and a journal administrator publishes it after review (Attafi et al. 2024). (4.11, 10.1)
18. The official site states that DOME originated within the ELIXIR Machine Learning Focus Group and that its development is guided by a Scientific Advisory Board and by input from ELIXIR groups, including the ELIXIR AI Ecosystem Focus Group. (10.6)
19. The Registry paper reports funding from ELIXIR. (10.7)

## 15. Sentences that need one named confirmation first

| Sentence | What has to be confirmed, and by whom |
| --- | --- |
| The built-in Copilot forwards the uploaded PDFs and the DOI to the DOME Copilot service developed at IFCA. | The operators confirm that the gradio url in the production configuration is the IFCA service (row 3.1). The code matches, and the URL is private. |
| The generative model runs on two NVIDIA V100 GPUs and the embedding model on one NVIDIA T4 GPU, within the AI4EOSC LLM component at IFCA-CSIC. | The IFCA authors confirm the GPUs and the site as they are today. Only the manuscript states it (rows 3.10, 3.11). Cite it as the authors' deployment description. |
| Each person can run the Copilot five times a day for free. | The operators implement and deploy the limit, then confirm the wording (section 11). |
| Europe PMC states that it is adding the DOME Registry and bio.tools as linked resources, with over 44,000 new links together (Jeffryes et al. 2026, doi 10.1093/nar/gkag1168). | A person copies the sentence from the article page (row 6.7). Keep "together". |
| The Registry's disclaimer says saved data stay private until the user publishes them. | Do not quote the third statement as a fact about behaviour. Either the maintainers change the disclaimer to name administrators, or the paper writes that saved entries are private until a Registry administrator publishes them (rows 2.5, 4.9). |

## 16. What the paper must not say

1. Do not say that authors or users publish their own entries. Only the admin role publishes (4.9).
2. Do not say that entries move through draft, submitted, reviewed and published states. Only private and public exist (4.8).
3. Do not say that a curator reviewed every AI-generated entry. The 998 AI-flagged entries were inserted in one bulk on 2026-03-27 and are public, and no review record is visible (4.12). The manual review text is an official statement of process only (4.10).
4. Do not say that Europe PMC links to DOME entries today. It has announced that it is adding them, and no links are visible yet (6.2, 6.6).
5. Do not attribute the 44,000 links to DOME alone (6.5).
6. Do not say that the V100 and T4 GPUs or the IFCA-CSIC site are documented by AI4EOSC or IFCA. Only the authors' manuscript says so (3.9 to 3.11).
7. Do not state the five-runs-a-day limit as a Registry feature unless it has been set up (section 11).
8. Do not say that every field the Copilot could not fill is marked "Not found". The tag uses an exact-match list of null phrases (notDefinedValues in dome-registry-core/src/review.ts:35-47). The Copilot's own null phrase "Not enough information is available" and the gate's refusal text "Not a relevant AI or machine learning publication" are not in that list, so those fields count as filled and carry no "Not found" tag.
9. Do not say that the relevance gate rejects every non-AI paper. It rejects only when the model replies exactly "False" after lower-casing and trimming (11.4).
10. Do not present chunk size 1024, overlap 200 or temperature 0.1 as settings chosen by the Copilot authors. They are library defaults (11.7, 11.8).
11. Do not say that EBI Search holds all entries. It holds 1,279, against 1,288 public (5.4).
12. Do not say that the Zenodo archive is current. It holds 280 records from 19 January 2026 (7.8).
13. Do not say that all cross-links from the Registry to Europe PMC, EBI Search or the Observatory are correct. See finding F1 in section 17 (7.10).
14. Do not say that the Bioschemas markup describes each entry's paper correctly. The citation sameAs links are wrong (7.6).
15. Do not say that GigaScience requires a DOME entry, or that several journals use DOME at submission. Only GigaScience and GigaByte are documented, and as an invitation inside a workflow (10.2 to 10.5).
16. Do not describe who controls an entry after publication. The Registry paper says the owner gives up control. The Data Science Journal article says the author "is handed control of their entry" (4.11, 10.2).
17. Do not say that the Registry keeps no trace of unsaved uploads anywhere. Use the disclaimer's own wording about stored extractions (2.3, 2.7).
18. Do not call the Registry MIT-licensed throughout. The licence files disagree (8.11).
19. Do not say that 285 plus 998 equals 1,288 (8.2).
20. Do not say that FAIRsharing record 6198 describes the DOME Recommendations. It describes the Registry. The Recommendations have record 10.25504/FAIRsharing.cf62c2 (7.4).
21. Do not give a launch date for the Registry. None is published (8.10).
22. Do not describe the deposit-tokens feature or anything from the branch feature/deposit-tokens (section 1 note).
23. Do not describe the GigaScience entry counts as one number. The live listing gives GigaScience 62 and GigaByte 2. The Data Science Journal article gives 55 submissions, 53 from GigaScience, in January 2026 (8.4, 8.5).

## 17. Findings for the maintainers (not for the paper text)

F1. Wrong PMIDs in the older human-annotated entries. For each of the 285 public entries without the AI flag I looked up the stored PMID in Europe PMC (EXT_ID with SRC:MED), compared the returned DOI with the entry's DOI, then looked up the entry's DOI and compared the title with the entry's title. Result: 139 entries carry a PMID that Europe PMC resolves to a different paper. All 139 belong to the 157 entries created on 2022-09-01 (88.5 percent of that import). In all 139 the entry's title matches its DOI. The 128 later human entries show 0 mismatches, and the 998 AI-flagged entries show 0 mismatches. Re-checked today:

| Entry | Stored PMID | The PMID resolves to | The DOI and title resolve to |
| --- | --- | --- | --- |
| 5i5yt6gjy3 | 26422234 | PATBox (doi 10.1371/journal.pone.0139571) | PMID 27222432, Cox process representation and inference (doi 10.1038/ncomms11729) |
| 4ord5sdl9n | 34258160 | A noninvasive multianalytical approach for lung cancer diagnosis (doi 10.1002/advs.202100104) | PMID 16524483, machine learning approaches to supporting the identification of photoreceptor-enriched genes (doi 10.1186/1471-2105-7-116) |
| vs7yv4y6i5 | 30877925 | Metabolome-based signature of disease pathology in MS (doi 10.1016/j.msard.2019.03.006) | PMID 17374164, predicting protein function by machine learning on amino acid sequences (doi 10.1186/1471-2164-8-78) |
| 3p7aj2vzii | 19994907 | Selective inhibition of DNA replicase assembly by a non-natural nucleotide (doi 10.1021/cb900218c) | PMID 18221567, gene function prediction using labeled and unlabeled data (doi 10.1186/1471-2105-9-57) |

Consequences seen so far. The wrong PMIDs feed the EUROPE_PMC cross-reference in EBI Search, and the Observatory matches papers to entries by PMID (row 7.10 shows a wrong link). If any analysis step matched Registry entries to papers by PMID, up to 139 of the 285 human entries would point to the wrong paper. Matching by DOI is safe in the entries checked. If Europe PMC builds its DOME links from the stored PMIDs, it would inherit the same error (untested).

F2. The live front end is ahead of main (section 1 note). The disclaimer's third statement and the code disagree (row 2.5).

F3. The Bioschemas citation link is the same wrong paper for every entry (row 7.6).

F4. The Zenodo archive and the EBI Search index are older than the live data (rows 5.4, 7.8).

F5. The root LICENSE.md describes CC BY 4.0 for curated lists of OSAI components, and README.md says MIT, which is why GitHub shows NOASSERTION (row 8.11).

F6. The Registry's "Not found" tag and "fields filled" count use an exact-match list that does not include the Copilot's own null phrases (section 16, item 8).

F7. The IFCA example nginx file caps request bodies at 100 MB, while the Registry page accepts one article plus 10 supplementary files of up to 50 MB each (rows 1.4, 3.4).

F8. The search filter parameter isAiGenerated is inverted with respect to its name (row 4.6).

## 18. What could not be checked

- The exact wording of the "Europe PMC in 2026" paragraph. OUP blocks scripted access and the fetch tool caps quotes at 125 characters (row 6.7).
- The full FAIRsharing record (JavaScript page, API needs sign-in).
- The production Copilot configuration (URL, credentials, deployed commit, environment values).
- A real Copilot run through the Registry page (needs an ORCID sign-in and would use shared compute).
- The public bioRxiv full text of the DOME Copilot paper (not served through Europe PMC), so the V100 and T4 sentence is checked only against the authors' manuscript file.
- APICURON, Matomo, LS Login and the DOME Wizard integrations listed on the Integrations page.
- Whether the AI4EOSC paper text read here (version v4) matches version v1 that the manuscript cites.
