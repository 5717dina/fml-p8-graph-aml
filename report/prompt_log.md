# Prompt log (P8)

This log lists the prompts I gave Claude Code during the project, in time order (dates in UTC). I wrote most prompts in Korean. Here they are translated into English and trimmed (typos, filler and small talk removed) without changing what I asked. Each **Claude** line is a one-line summary of what came back, and **Decision** is what I did with it. The brief's model prompts are placed at the stage where they apply, marked **Brief prompt**, with where that work was done.

## 1. Topic and proposal

**2026-12-03**  
**Me:** The final project brief is here [brief PDF link]. The schedule changed, so I need a 3-page proposal by tomorrow. Recommend a topic with reasons. I am working alone.  
**Claude:** Summarised the eight projects and recommended a few that fit one person.

**Me:** P8 also looks interesting. Compare P2 and P8 by difficulty and required work.  
**Claude:** Side-by-side comparison of data, models, app and agents for both.  
**Decision:** P8.

**Me:** Write the proposal in the format of this PDF [reference proposal from another course]. Follow its flow and formatting, but only as an overall frame, since the topic is different.  
**Claude:** 3-page Korean proposal in that layout.

**Me:** Remove content like this [approval button, demo mode, scenario list, agent-team notes]. Do not split roles between agents and the analyst in the proposal.  
**Claude:** Removed those parts.

**Me:** Review the proposal independently.  
**Claude:** List of fixes (no neighbour labels in the app, time-step column excluded, refit on steps 1-34, step-block bootstrap, H4 on the post-43 drop). Applied.

**Me:** Why is the research question a model comparison? Make the question about detecting laundering on the transaction graph, and whether it still works after the dark-market shutdown.  
**Claude:** Reframed the question around graph detection and performance after step 43.

**Me:** I edited the Korean draft. Translate it into English as it is.  
**Claude:** English proposal, 3 pages, diagrams redrawn in English.

## 2. Data, models and experiments

**Brief prompt:** Set up the folder as a Python project (data, src, models, app, tests, figures, report), write the course rules into CLAUDE.md, create a venv, .gitignore and .env.example.  
**Done here:** Folder layout, CLAUDE.md rules, .gitignore and .env.example in the repository.

**Brief prompt:** Build a producer-reviewer team: data-engineer, ml-modeler, leakage-auditor, agent-engineer, app-builder, report-writer.  
**Done here:** .claude/agents/ (six agents) and .claude/skills/reproduce.

**Brief prompt:** Load Elliptic, report nodes, edges, features and labels per step, plot the illicit share, split train 1-34 / test 35-49.  
**Done here:** First run. Files taken from the Elliptic release because the download host was blocked; figures/fig1_illicit_by_step.png; validation 30-34; unknown nodes kept out of the loss.

**Brief prompt:** Show the first and last 5 rows, the shape and missing values; open each saved figure and say if anything looks suspicious.  
**Done here:** Data summary and figure checks in the first run.


**2026-12-04**  
**Me:** Now carry out the project.  
**Claude:** Loaded Elliptic, trained RF, GCN (5 seeds) and RF + GCN embedding on steps 1-34 and tested on 35-49. RF (all features) F1 0.815, GCN 0.567, every model F1 <= 0.06 after step 43, PSI does not rise after 43.

## 3. Extensions

**2026-12-17**  
**Me:** What did the original Elliptic authors do, and what does my study add?  
**Claude:** Weber et al. also found RF > GCN and noted the step-43 collapse. My addition is the test of what recovers performance after the shift.

**Me:** Here are notes from another course [IIE4123: RNN, attention, time-series models]. Explore ways to raise performance with time-series or attention structures.  
**Claude:** Six ranked options, from EvolveGCN/GAT to label-delay retraining.  
**Decision:** Run option 2 first, then 1 and 2.

**Me:** (results of option 2 and 1) So nothing really improved?  
**Claude:** The new architectures did not beat RF (GAT 0.390, EvolveGCN 0.430, fusion ~0.55). Retraining with a one-step label delay and a re-tuned threshold raised post-43 F1 from 0.029 to 0.635. With delays of 2 and 4 steps it fell to 0.496 and 0.070.

**Me:** Can we use masking so the model keeps learning from test-period data?  
**Claude:** Only labels that would already be known at step t can be used. That is the label-delay retraining (steps <= t - d) already run.

**Me:** Can the feature engineering be improved?  
**Claude:** Tried extra features. F1 stayed at 0.78-0.81, no gain over RF.

## 4. App and agents

**Brief prompt:** Write app/agents.md from the brief's agent table: job, inputs, tools, next step, what it must never do.  
**Done here:** app/agents.md.

**Brief prompt:** Implement agents.md in LangGraph, show one demo trail, and list anything that could not be implemented.  
**Done here:** app/agents.py; the agent trail is visible in the app.

**Brief prompt:** Open the deployed app, run tests/scenarios.md and check each answer against report/.  
**Done here:** tests/scenarios.md (ten scenarios, three hostile), 10 / 10 passed.


**2026-12-17**  
**Me:** Do we also have to build an app?  
**Claude:** Yes. The brief makes the app and agents 20 of 100 points (public URL, demo mode, visible agent trail, 2-minute video).

**Me:** Before going on, show me the app's UI/UX, and list every step left in the project.  
**Claude:** UI review with problems found, and the remaining checklist.

**Me:** Redesign the P8 app with this design board [from another project] and fix the problems we found.  
**Claude:** New theme, no sidebar, demo scenarios, analyst Escalate/Dismiss buttons, wider Supervisor refusals.

**2026-12-18**  
**Me:** Streamlit says the repo does not exist. Also remove Claude from my GitHub commits.  
**Claude:** Rewrote the commit history without Claude lines and fixed the deploy settings. App live at https://forfml.streamlit.app.

**Me:** We decided to add the retraining loop to the app. Apply it.  
**Claude:** Retrain button that refits RF on labels known at step t (delay 1, 2 or 4) and re-tunes the threshold. Frozen model stays the default.

## 5. Report

**Brief prompt:** Ask the leakage-auditor to list every place where future information could reach a feature, label, scaler or hyperparameter.  
**Done here:** report/leakage_audit.md, all checks passed.


**2026-12-17**  
**Me:** Draft a report outline from our results: sections, contents and layout.  
**Claude:** Outline with section contents and figure placement.

**2026-12-18**  
**Me:** Write the table of contents for the P2 and P8 reports. For the app, add who would use it and what they get.  
**Claude:** Korean table of contents for both reports.

**Me:** Write the final report for each project. No sentence should read as AI-written.  
**Claude:** 5-page English report from the saved result tables.

**Me:** Use this file [term paper from another course] as the format only, in English.  
**Claude:** Report rebuilt in a two-column paper layout, 5 pages.

## 6. Presentation and demo

**2026-12-15**  
**Me:** Which of P2 and P8 is better to present?  
**Claude:** Recommended P8 for the talk.

**2026-12-17**  
**Me:** Draft a presentation script for P8 in English, about 5-7 minutes. No AI buzzwords, a real opening, spoken rhythm, delivery cues.  
**Claude:** Script of about 6 minutes.

**Me:** Check the new experiment results and redesign the flow.  
**Claude:** 7-slide flow: data, better models fail, collapse after 43, retraining recovers, demo, conclusion.

**Me:** Change sentences that address the audience into statements, and mention briefly that feature engineering did not help.  
**Claude:** Script revised.

**Me:** Rewrite the script so it sounds like a student explaining their own project. Keep the 7 parts, every number and condition, and do not invent results or experiences.  
**Claude:** Revised script with the same content.

**Me:** Make slides from this, using only the layout of my slides from another course. For the app part I will only show the screen.  
**Claude:** 7-slide deck with the script as speaker notes.

**Me:** Why did we not push EvolveGCN further when it rose at the end? Why did GCN, EvolveGCN and GAT fall short of RF?  
**Claude:** EvolveGCN's late rise came from 2 of 5 seeds. The 166 features already include neighbour aggregates, so the graph models help mainly when only local features are used.

**2026-12-18**  
**Me:** What is the label delay, and what exactly was done? Fix the script so this flow is clear, connect it to the app, and end slide 7 with a conclusion that follows from it.  
**Claude:** Script slides 5-7 rewritten around when labels arrive and how the app's Retrain uses them.

**Me:** I will record the demo myself. Tell me the order to show things in for the P8 and P2 apps.  
**Claude:** A 2-minute click order for each app.
