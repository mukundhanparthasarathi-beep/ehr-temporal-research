"""Generate the five-page technical report entirely from saved experiment results."""
from pathlib import Path
from html import escape
import json
import pandas as pd
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak,Image
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet,ParagraphStyle
from reportlab.lib.enums import TA_LEFT

ROOT=Path(__file__).resolve().parents[1]
NAMES={'counts_lr':'Counts LR','temporal_lr':'Temporal LR','order_transformer':'Order transformer','time_transformer':'Time transformer'}

def build():
    results=ROOT/'results'
    table=pd.read_csv(results/'tables/comparison.csv')
    runs=pd.read_csv(results/'tables/runs.csv')
    boot=pd.read_csv(results/'tables/paired_bootstrap.csv')
    interventions=pd.read_csv(results/'tables/interventions.csv')
    stress=pd.read_csv(results/'tables/noise_prevalence_stress.csv')
    manifest=json.loads((results/'manifest.json').read_text())
    out=ROOT/'reports';out.mkdir(exist_ok=True)
    styles=getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportBody',fontName='Helvetica',fontSize=9.5,leading=14,spaceAfter=9,textColor=colors.HexColor('#243e4b')))
    styles.add(ParagraphStyle(name='SmallNote',fontName='Helvetica',fontSize=8,leading=11,spaceAfter=6,textColor=colors.HexColor('#5b707b')))
    styles.add(ParagraphStyle(name='ReportTitle',fontName='Helvetica-Bold',fontSize=26,leading=31,spaceAfter=17,textColor=colors.HexColor('#123341')))
    styles['Heading1'].textColor=colors.HexColor('#008f83');styles['Heading1'].fontSize=16
    styles['Heading2'].textColor=colors.HexColor('#123341');styles['Heading2'].fontSize=12
    story=[];markdown=[]
    def title(t): story.append(Paragraph(escape(t),styles['ReportTitle']));markdown.append('# '+t)
    def heading(t): story.append(Paragraph(escape(t),styles['Heading1']));markdown.append('## '+t)
    def paragraph(t,small=False): story.append(Paragraph(escape(t),styles['SmallNote' if small else 'ReportBody']));markdown.append(t)
    def page(): story.append(PageBreak())
    def image(name,w=490):
        from PIL import Image as PILImage
        p=results/'figures'/name
        with PILImage.open(p) as im: h=w*im.height/im.width
        story.append(Image(str(p),width=w,height=h));story.append(Spacer(1,8))
        markdown.append(f'![{name}](../results/figures/{name})')
    def grid(rows,widths=None):
        content=[[Paragraph(escape(str(x)),styles['SmallNote']) for x in r] for r in rows]
        t=Table(content,colWidths=widths,hAlign='LEFT',repeatRows=1)
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#e0eeeb')),('VALIGN',(0,0),(-1,-1),'TOP'),('BOTTOMPADDING',(0,0),(-1,-1),4),('TOPPADDING',(0,0),(-1,-1),5),('LINEBELOW',(0,0),(-1,0),.7,colors.HexColor('#8badac')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f6f8f8')])]))
        story.append(t);story.append(Spacer(1,9))
        markdown.extend(['| '+' | '.join(map(str,r))+' |' for r in rows[:1]]+['|'+'---|'*len(rows[0])]+['| '+' | '.join(map(str,r))+' |' for r in rows[1:]])
    title('When does the timeline matter?')
    paragraph('Temporal representation learning for longitudinal patient risk prediction',small=True)
    paragraph('Initial research demonstration for Moshir Harsh | 16 November 2026 | Synthetic data only',small=True)
    heading('Motivation and hypothesis')
    paragraph('Longitudinal EHR models combine information about which events occurred, their order and the elapsed time between them. A high discrimination score alone does not reveal which information a model uses. This project asks when explicit time inputs improve prediction, and whether a simple engineered baseline can recover the same signal. The hypothesis is conditional: time helps when the outcome depends on timing, while count-sufficient tasks need no temporal representation. The present work is a functioning methods prototype, not a clinical risk model or proof of publication novelty.')
    heading('Controlled synthetic mechanisms')
    paragraph('Each task contains 5,000 patient histories of 5-50 abstract events. Codes 1 and 2 are a unique adjacent marker pair placed randomly in each history; codes 3-23 represent other abstract diagnoses/medications. The marker orientation and interval are independently randomized. Other gaps are log-normal. All events precede day 0, and a binary outcome is assessed at day 180. Separate random generators govern events and Bernoulli labels. The event histories are shared across tasks; only the labeling mechanism differs.')
    grid([['Task','Rule activating higher probability'],['Frequency','At least two occurrences of token 3'],['Order','Marker A precedes marker B'],['Gap','Absolute A-B interval below 14 days'],['Negative control','Gap labels shuffled independently within each split']],[100,390])
    paragraph('Outcome probability is 0.80 when the rule holds and 0.10 otherwise. This adds irreducible label noise. The synthetic disease process, prevalence and observation process are intentionally simplified and should not be interpreted as epidemiology. No real patient data are used.')
    heading('Models and protected evaluation')
    paragraph('Count-based and temporal-feature logistic regressions accompany two matched PyTorch encoders (2 layers, 64 hidden units, 4 heads, masked mean pooling). Both encoders contain the same time projection; its inputs are zeroed in the order-only ablation. The time model receives log inter-event gaps and log time to cutoff. The temporal regression deliberately includes the marker order, gap and true 14-day boundary, plus count/recency/window features. It is a strong mechanism-informed comparator with privileged feature knowledge.')
    paragraph('A fixed patient-level 70/15/15 split gives 3,500 training, 750 validation and 750 test patients. Seeds 17, 29 and 43 vary initialization and training order, not the cohort. Eight AdamW epochs are fixed in advance; validation log loss selects the checkpoint. Logistic regression selects C from four values by validation loss. Validation Youden J selects classification thresholds. Test predictions are generated only after selection. All inputs exclude labels, outcome time and oracle probability.')
    page()
    title('Measured model comparisons')
    paragraph('Mean +/- sample SD over three optimization seeds on the same fixed test cohort. AP denotes average precision, the reported AUPRC definition. The deterministic regressions have zero seed SD by design. This does not imply zero sampling uncertainty.',small=True)
    rows=[['Task / test prevalence','Model','AUROC','AP','Brier','Fit s']]
    for scenario in ['frequency','order','gap','shuffled']:
        sub=table[table.scenario==scenario].set_index('model')
        prev=runs[runs.scenario==scenario].prevalence.iloc[0]
        for i,model in enumerate(NAMES):
            r=sub.loc[model]
            rows.append([f'{scenario} / {prev:.3f}' if i==0 else '',NAMES[model],f'{r.auroc_mean:.3f} +/- {r.auroc_std:.3f}',f'{r.auprc_mean:.3f} +/- {r.auprc_std:.3f}',f'{r.brier_mean:.3f}',f'{r.seconds_mean:.2f}'])
    grid(rows,[90,112,94,94,48,52])
    paragraph('Full log loss, sensitivity, specificity, selected thresholds and per-seed values are in results/tables/runs.csv and comparison.csv. Fit runtime includes training and validation selection, excludes feature construction/test inference, and reflects this laptop only. Different model families use different tuning procedures. Neural parameter counts match, but effective time-dependent capacity differs by design.')
    gap=table[table.scenario=='gap'].set_index('model')
    frequency=table[table.scenario=='frequency'].set_index('model')
    order=table[table.scenario=='order'].set_index('model')
    findings=f"For the gap task, AUROC was {gap.loc['time_transformer','auroc_mean']:.3f} for the time-aware transformer, {gap.loc['order_transformer','auroc_mean']:.3f} for the order-only transformer and {gap.loc['temporal_lr','auroc_mean']:.3f} for temporal regression. For the order task, counts achieved {order.loc['counts_lr','auroc_mean']:.3f} versus {order.loc['order_transformer','auroc_mean']:.3f} for the order-only transformer. Frequency-task count regression achieved {frequency.loc['counts_lr','auroc_mean']:.3f}. These are empirical outcomes of this fixed experiment, not general architecture rankings."
    paragraph(findings)
    b=boot[(boot.scenario=='gap') & boot.comparison.str.endswith('order_transformer')].iloc[0]
    paragraph(f"The paired bootstrap AUROC difference for the gap-task seed ensemble (time minus order) was {b.delta:.3f}, with a 95% percentile interval [{b.low:.3f}, {b.high:.3f}] from 300 patient resamples. This conditional interval does not account for a new training cohort, hyperparameter search, different generators or institutional variation. No multiplicity-adjusted confirmatory claim is made.")
    page()
    title('Discrimination, calibration and learning')
    image('comparison.png')
    paragraph('Figure 1. Held-out AUROC with seed SD. The dashed line indicates chance ranking. The shuffled condition tests for spurious input-label learnability, but a passing control cannot establish that every leakage pathway has been excluded.',small=True)
    image('gap_diagnostics.png')
    paragraph('Figure 2. Gap-task ROC, precision-recall and quantile-bin calibration curves for seed 17. The horizontal PR reference is empirical prevalence. Calibration estimates in 750 test patients are noisy and are shown without bin uncertainty. These diagnostics are descriptive and were not used for model selection.',small=True)
    image('training.png')
    paragraph('Figure 3. Training and validation cross entropy for seed 17. Dashed lines show training loss. Limited-budget failure to recover an available signal is an optimization finding, not evidence that the representation can never learn it. A follow-up experiment should set a new validation-driven budget and reserve a new confirmatory test cohort.',small=True)
    paragraph('Log loss and Brier score evaluate probabilities, whereas AUROC evaluates ranking. A model can rank well but remain poorly calibrated. The present demonstration does not apply post-hoc calibration; a later study should fit any calibrator using validation data alone and evaluate it on an untouched cohort.')
    page()
    title('Perturbation and distribution checks')
    paragraph('The first 200 held-out patients receive three prespecified edits: reverse the two marker identities, set their interval to 5 days, or set it to 50 days. Each edit preserves the multiset of event codes. Earlier timestamps shift to preserve strict chronology and the cutoff. The synthetic rule supplies an expected probability change; no new sampled outcome is assigned to an edited patient. These probes may alter recency as well as the pair interval and are not causal interventions on patients.')
    sub=interventions[(interventions.scenario=='gap') & (interventions.intervention=='long_gap')].set_index('model')
    rows=[['Gap task: 50-day edit','Mean absolute change','Oracle-delta MAE','Direction accuracy*']]
    for model in NAMES:
        r=sub.loc[model]
        rows.append([NAMES[model],f'{r.mean_absolute_change:.3f}',f'{r.oracle_delta_mae:.3f}',f'{r.direction_accuracy:.3f}'])
    grid(rows,[160,110,110,110])
    paragraph('*Direction accuracy uses only patients whose oracle probability changes. Zero model change counts as incorrect for these patients. Complete order, frequency and short-gap probes are in interventions.csv. A small mean absolute change is desirable for irrelevant edits, but undesirable when the known mechanism changes.',small=True)
    paragraph('Counts are structurally invariant to every edit, and the order-only transformer is structurally invariant to a gap-only edit. These provide exact software checks. A learned model can still react in the wrong direction to an informative edit. Direction alone ignores effect magnitude, so oracle-delta mean absolute error is also reported. The demo displays three-seed average probabilities; its seed SD is not a patient-level confidence interval.')
    heading('Frozen-model noise and prevalence stress')
    paragraph('Gap-task models are frozen and applied to 1,000 independently generated histories for each noise setting. Histories are shared across settings, while the outcome probabilities change. No stress result selects a model. This evaluates degradation under label-noise/prevalence shifts; observation-process shifts are a proposed extension, not an executed experiment.')
    rows=[['P0 / P1','Prevalence','Model','AUROC','AP','Brier']]
    for _,r in stress[stress.model.isin(['temporal_lr','time_transformer'])].iterrows():
        rows.append([f'{r.negative_probability:.2f}/{r.positive_probability:.2f}',f'{r.prevalence:.3f}',NAMES[r.model],f'{r.auroc:.3f}',f'{r.auprc:.3f}',f'{r.brier:.3f}'])
    grid(rows,[65,65,150,70,70,70])
    paragraph('Changing prevalence changes the precision-recall reference and may damage calibration even when rank discrimination persists. A lower AP in a rarer-outcome setting should therefore be interpreted alongside prevalence. Real cancer outcomes can be far rarer than any scenario here; this experiment does not reproduce clinical screening workloads.')
    page()
    title('Limitations and next decisions')
    paragraph('This demonstration isolates information types using a small vocabulary, an adjacent marker pair and threshold rules. It omits repeated visits, simultaneous codes, missingness, informative sampling, variable follow-up, censoring, competing events and real coding practices. The same fixed generator and cohort are reused across training seeds. Three-seed SD measures optimization variation only. The engineered temporal comparator knows the mechanism. Eight epochs may underfit harder rules, and only a small validation-selected search is used. Generalization beyond these conditions is untested.')
    heading('Relationship to the supplied papers')
    paragraph('Med-BERT [1] motivates structured EHR representations and optional future pretraining. Foresight 2 [2] fine-tunes LLMs on contextualized patient timelines derived from hospital notes; this prototype has neither an LLM nor text extraction. Zheng et al. [3] motivates risk prediction from diagnosis and medication histories, but these abstract tokens and outcomes do not reproduce PDAC. GenEHR v4 [4] explicitly represents irregular visit intervals with RATE and uses supervised cancer adaptation; our continuous projection is not RATE or GenEHR. Delphi-2M [5] models competing disease trajectories, which this binary classifier omits.')
    heading('A plausible research direction, not a novelty claim')
    paragraph('CEHR-BERT [6] already studies temporal representations and component ablations. Tokenization Tradeoffs [7] already examines encoding factors and efficiency. A candidate next question is whether temporal models learn disease dynamics or the process of receiving care. Build a generator with separate latent disease and visit processes, vary their relationship across environments, and compare count-preserving sensitivity and transportability. Replicate across independent generator seeds and stronger sequence baselines. A broader prior-work review is required before claiming originality.')
    paragraph('With the PI, select an authorized cohort and endpoint, define incident disease, eligibility, lookback, exclusions and outcome ascertainment, and plan censoring-aware analysis. Use patient separation plus calendar-time and external-site validation where feasible. Evaluate calibration, subgroup uncertainty, utilization confounding and practical workload. Optional masked-event pretraining comes after this foundation. Governance and data access remain prerequisites; no restricted records have been downloaded.')
    heading('References and reproducibility')
    refs=[
        '[1] Rasmy et al. Med-BERT. npj Digital Medicine (2021). doi:10.1038/s41746-021-00455-y.',
        '[2] Kraljevic et al. Foresight 2. Supplied 2024 preprint. arXiv:2412.10848.',
        '[3] Zheng et al. Pancreatic cancer risk prediction using deep sequential modeling. Supplied 2025 preprint. doi:10.1101/2025.03.03.25323240.',
        '[4] Khan et al. Identifying cohorts at elevated risk of cancers using generative modeling of patient health states. Supplied GenEHR v4, 24 Oct 2026. doi:10.64898/2026.09.09.26362676.',
        '[5] Shmatko et al. Learning the natural history of human disease with generative transformers. Supplied 2024 preprint. doi:10.1101/2024.06.07.24308553.',
        '[6] Pang et al. CEHR-BERT. PMLR 158 (2021), pp. 239-260. proceedings.mlr.press/v158/pang21a.html.',
        '[7] Guo et al. Tokenization Tradeoffs in Structured EHR Foundation Models. 2026 preprint. arXiv:2603.15644.'
    ]
    for ref in refs: paragraph(ref,True)
    paragraph(f"Environment: PyTorch {manifest['torch']}; device CPU; {manifest['logical_cpus']} logical CPUs reported, four training threads. {len(runs)} completed fits. Config, seed-specific predictions, fitted artifacts, curves and tests accompany the report. Full methods/source boundaries and the real-EHR plan are in the reports folder.",True)
    def footer(c,doc):
        c.setStrokeColor(colors.HexColor('#d0dedf'));c.line(48,41,547,41)
        c.setFont('Helvetica',8);c.setFillColor(colors.HexColor('#607580'))
        c.drawString(48,27,'Temporal Evidence Lab | Synthetic research demonstration')
        c.drawRightString(547,27,str(doc.page))
    SimpleDocTemplate(str(out/'research_summary.pdf'),pagesize=(595.28,841.89),rightMargin=48,leftMargin=48,topMargin=42,bottomMargin=55,title='Temporal Evidence Lab: research summary',author='Student research prototype').build(story,onFirstPage=footer,onLaterPages=footer)
    (out/'research_summary.md').write_text('\n\n'.join(markdown),encoding='utf-8')
    print(findings)
    print('Report written to '+str(out/'research_summary.pdf'))

if __name__=='__main__': build()
