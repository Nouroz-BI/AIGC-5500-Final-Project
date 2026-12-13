"""Typeset the course PDFs using the exact tables exported by the master notebook."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.utils import ImageReader, simpleSplit
from reportlab.pdfbase.pdfmetrics import stringWidth
from reportlab.pdfgen.canvas import Canvas


INK = '#102F38'
TEAL = '#00685F'
MUTED = '#45616B'
WHITE = '#FFFFFF'
MINT = '#ABEFCE'
BODY = 'Helvetica'
BOLD = 'Helvetica-Bold'


class Page:
    """Use PDF text throughout so numbers stay searchable at presentation size."""

    def __init__(self, path, size, title):
        self.w, self.h = size
        self.pdf = Canvas(str(path), pagesize = size, invariant = True, pageCompression = 1)
        self.pdf.setTitle(title)
        self.pdf.setAuthor('MVPs, Humber Polytechnic')
        self.number = 0

    def start(self, background = WHITE):
        if self.number:
            self.pdf.showPage()
        self.number += 1
        self.pdf.setFillColor(HexColor(background))
        self.pdf.rect(0, 0, self.w, self.h, fill = 1, stroke = 0)

    def text(self, x, y, text, size, color = INK, bold = False, right = False):
        font = BOLD if bold else BODY
        width = stringWidth(text, font, size)
        left = x - width if right else x
        if left < -0.01 or left + width > self.w + 0.01 or y > self.h or y < size * 0.65:
            raise ValueError(f'Outside page {self.number}: {text}')
        self.pdf.setFont(font, size)
        self.pdf.setFillColor(HexColor(color))
        self.pdf.drawString(left, self.h - y, text)

    def paragraph(self, x, y, message, width, size, color = INK, bold = False):
        lines = simpleSplit(message, BOLD if bold else BODY, size, width)
        for line in lines:
            self.text(x, y, line, size, color, bold)
            y += size * 1.33
        return y

    def picture(self, path, x, top, width, height, crop = None):
        # Place a detail of the supplied figure when only one photograph is needed.
        image = ImageReader(str(path))
        w, h = image.getSize()
        u, v, sw, sh = crop or (0, 0, w, h)
        ratio = min(width / sw, height / sh)
        x += (width - sw * ratio) / 2
        top += (height - sh * ratio) / 2
        self.pdf.saveState()
        clip = self.pdf.beginPath()
        clip.rect(x, self.h - top - sh * ratio, sw * ratio, sh * ratio)
        self.pdf.clipPath(clip, stroke = 0)
        self.pdf.drawImage(image, x - u * ratio, self.h - top - (h - v) * ratio,
                           w * ratio, h * ratio, mask = 'auto')
        self.pdf.restoreState()

    def table(self, frame, x, top, width, row, size, highlight = ()):
        rows = [list(frame.columns), *frame.astype(str).values.tolist()]
        measure = [max(stringWidth(line, BOLD, size) for line in col) for col in zip(*rows)]
        pad = (width - sum(measure)) / len(measure)
        if pad < 4 or top + len(rows) * row > self.h - 31:
            raise ValueError(f'Table does not fit page {self.number}: {rows[0]}, pad {pad}')
        for index, values in enumerate(rows):
            focus = index > 0 and values[0] in highlight
            bg = INK if index == 0 else ('#D4F3E7' if focus else ('#EFF4F4' if index % 2 else WHITE))
            self.pdf.setFillColor(HexColor(bg))
            self.pdf.rect(x, self.h - top - row, width, row, fill = 1, stroke = 0)
            start = x
            for j, (value, length) in enumerate(zip(values, measure)):
                anchor = start + pad / 2 + (length if j else 0)
                self.text(anchor, top + row / 2 + size * 0.34, value, size,
                          WHITE if index == 0 else (TEAL if focus else INK), index == 0 or focus, j > 0)
                start += length + pad
            top += row
        return top


class Report(Page):
    def heading(self, title, source):
        if self.number and self.y > 754:
            raise ValueError(f'Page {self.number} ends too close to its footer at {self.y}')
        self.start()
        self.text(42, 37, 'HUMBER     /     AIGC 5500     /     MVPs', 9, TEAL, True)
        self.text(570, 37, 'SORT OR ESCALATE', 9, MUTED, True, True)
        self.text(42, 78, title, 26, INK, True)
        self.text(42, 766, source, 8.5, MUTED)
        self.text(570, 766, f'{self.number:02d}   /   10', 9, TEAL, True, True)
        self.y = 109

    def body(self, message):
        self.y = self.paragraph(42, self.y, message, 528, 11) + 8

    def sub(self, message):
        self.text(42, self.y + 3, message, 14, TEAL, True)
        self.y += 24

    def data(self, table, highlight = (), row = 21, size = 9.5):
        self.y = self.table(table, 42, self.y - 7, 528, row, size, highlight) + 23

    def exhibit(self, path, height, caption):
        self.picture(path, 42, self.y - 9, 528, height)
        self.y = self.paragraph(42, self.y + height + 4, caption, 528, 9.5, MUTED) + 10


def report(folder, t, art):
    p = Report(folder / 'Report.pdf', (612, 792), 'Sort or Escalate | AIGC 5500 project report')
    p.heading('Brief and data', 'Evidence    BRIEF.md, data preparation, split audit and resolution pilots')
    p.sub('Sort or Escalate')
    p.body('Reliable waste classification under a laptop CPU budget. A sorting operator needs a suggestion for one of nine materials. A missed textile can contaminate another stream. We recommend a calibrated ResNet-18 with a textile decision weight for a supervised classroom trial. Its weakest results come from difficult images that a real operator would need help with.')
    p.sub('What counted as success')
    p.body('The December 3 scope and its recorded clarifications set four limits before comparisons. Median latency must stay at or below 25 ms and the 95th percentile at or below 50 ms. Saved weights and buffers must fit in 50 decimal MB. The system must identify at least 70% of validation textiles. A deferred textile counts as a miss. We required all three training seeds to pass.')
    p.sub('From 4,752 RealWaste images to 4,681 active images')
    p.body('We found no identical decoded RGB hashes. Difference hashes within four bits flagged 442 pairs. Visual inspection of six pairs confirmed that Food Organics 81 and 82 show the same photograph. We kept 81 and excluded 82 before splitting. The resulting test count is 720, one below plan. The 436 unreviewed pairs leave a risk of visual overlap.')
    p.data(t['splits'])
    p.body('Within each class, seed 2026 fixed a shuffled allocation of 60%, 10% and 15% rounded down, with the remainder for test. We withheld 70 training textiles to cap training at 120 (4.32%). The second group is the lowest fifth by grayscale standard deviation in each split, with image ID breaking ties. Validation contains five low-contrast textiles and test contains six.')
    p.sub('Input resolution and comparison rules')
    p.body('A three-epoch pilot gave 48.03% validation macro F1 at 64 pixels and 46.57% at 128. The larger input missed the required three-point gain. All models use 64 × 64 RGB and shared training statistics. We fit thresholds, calibration and the router on holdout only. We used validation for selection and opened test once after freezing the policy.')
    p.body('Tables list training seeds 0, 1 and 2 in order. F1 and recall use percentages. Spread is the sample standard deviation across training runs. All seeds see the same images.')

    p.heading('Baseline and training foundations', 'Evidence    Notebook 01, study 223d9b170280de72, tuning trials and paired ablation')
    p.sub('Can a small network recognize the rare class?')
    p.body('The baseline pools RGB to 16 × 16 and passes it through 128 ReLU units to nine logits. It has 99,593 parameters. The scratch CNN has 94,857 parameters. Its three convolution blocks use 32, 64 and 128 channels, batch normalization, ReLU and pooling. Global pooling limits the size of the classifier. Dropout of 0.2 reduces reliance on individual features.')
    p.body('We first trained on nine examples for 200 updates. Both networks memorized the batch with finite gradients. This check caught no obvious training failure and says nothing about generalization.')
    p.sub('Matched classifier recipe')
    p.body('We used AdamW to separate weight decay (0.01) from the adaptive update. Batch size 64 kept each step small enough for the laptop. Gradient clipping at 1.0 limited large updates. A one-epoch warm-up eased the model into training, then cosine decay reduced the step size. We used training-channel means and standard deviations, with no augmentation or class weighting.')
    p.body('At seed 0 we tested learning rates 0.001 and 0.0003 for ten epochs each. We selected by validation macro F1, then lower loss and earlier epoch. Both architectures selected 0.001. Reusing the selected trial at seed 0 gave eleven fits including the ablation. The holdout predictions came after model selection.')
    p.sub('Validation results across 710 images')
    p.data(t['foundations'], ['Scratch CNN'], row = 25)
    p.body('The CNN improved macro F1 by 3.82 percentage points over the pooled baseline. It still found only four to seven of 47 textiles. An operator judging the model by the average across classes would miss that failure.')
    p.sub('Removing warm-up did not change textile counts')
    p.body('We paired the initial weights and epoch orders and removed only the warm-up. Macro F1 changed by +0.90, +0.89 and -0.21 points. The mean gain of 0.53 points was small and changed direction in the third run. Textile hits stayed at 7, 7 and 4. We retained the original CNN as the common control for augmentation and routing.')

    p.heading('Adaptation', 'Evidence    Notebook 02, study 97fb2041c7d85535, per-seed metrics and selected configurations')
    p.sub('What did the pretrained weights contribute?')
    p.body('We used the public torchvision ResNet18_Weights.IMAGENET1K_V1 checkpoint and replaced its classifier with a nine-class head. An input transform converts the shared normalized tensors to the distribution expected by ImageNet weights. The control trains the same architecture from random initialization.')
    p.body('Head-only training updated the final linear layer. Low-rank adaptation trained rank-8 updates with scale parameter 16 in the residual 3 × 3 convolutions, plus the head. Both kept the frozen backbone batch normalization in evaluation mode. Full fine-tuning halved the learning rate at each step from the head toward the stem to preserve earlier features.')
    p.body('Each condition used the two-rate seed-0 search and the ten-epoch AdamW budget. All selected 0.001. The control used a uniform rate, so the comparison with full fine-tuning reflects the schedule as well as initialization.')
    p.sub('Validation performance')
    p.data(t['adaptation'], ['Full FP32'], row = 23)
    p.sub('Training cost on the RTX 3060 Laptop GPU')
    p.data(t['training'], ['Low-rank adapters'], row = 23)
    p.body('Full fine-tuning gained 13.34 macro F1 points over random initialization and found 31, 35 and 36 textiles. Seed 0 needed 33 hits to pass. A mean above 70% concealed that shortfall. Training the head alone slightly trailed random initialization in macro F1.')
    p.body('The adapters updated 274,944 parameters plus 4,617 in the head, about 2.5% of the full count. They reached 79.55% macro F1. The reduction in trainable parameters did not produce shorter mean training time. Merging the updates also left inference state close to 45 MB. We carried full fine-tuning into the next comparisons.')

    p.heading('Generated data', 'Evidence    Notebook 03, study 493a7b9b36b1754c, sample quality and nearest training neighbors')
    p.sub('Does a generator add more than another look at the real images?')
    p.body('We trained one conditional variational autoencoder per seed on 2,778 training images. Four convolutional stages encode the input into a 64-dimensional latent space. The material label conditions the encoder and decoder. Adam at 0.001 ran for 40 epochs with a ten-epoch KL warm-up. We kept the last epoch and generated 120 textiles per seed.')
    p.body('The scratch CNN saw either no additions, 120 repeated real textiles or 120 generated textiles. Repetition doubled each retained textile once. The two expanded sets had 2,898 images each. The three conditions shared starting weights within seed and selected 0.001 in the same two-rate search. These CPU runs have their own control. All additions stayed in training.')
    p.data(t['generation'], ['Repeat real'], row = 22)
    p.body('Real repetition helped most in every seed. Its false textile calls also rose from 2, 3 and 0 to 12, 15 and 15 among 663 negatives. Generated samples improved mean recall less and reduced macro F1 in seed 0. All nine runs missed each of the five low-contrast textiles.')
    p.exhibit(art['neighbors'], 157, 'Generated textiles above their closest training examples in seed 0. The closest examples include several non-textile materials. The distance screen alone cannot establish copying.')
    p.sub('Quality and memorization')
    p.body('The baseline CNN classified none of 360 generated samples as textiles. In its feature space, the Fréchet distance to validation textiles was about 38 to 55 for generated samples and 2.6 to 2.9 for training textiles. The classifier itself struggles with textiles, which limits this diagnostic.')
    p.body('Three samples were closer to training data than the closest validation textile was. Their neighbors were glass or plastic. This narrow screen cannot rule out memorization. The downstream control gives the clearer answer for this model and dataset.')

    p.heading('Decision layer', 'Evidence    Notebook 04, validation v2, per-seed rewards, action rates and measured CPU replay')
    p.sub('When should the system pay for a second model?')
    p.body('The reward was +1 for a correct answer, -2 for a typical error, -4 for a textile miss and -0.25 for review. We subtracted 0.1 × latency in ms / 50. Escalation pays both inference costs. A policy could avoid errors by referring everything to a person or ignore the cheap option and always use ResNet. We flagged action shares of at least 95% and review above 50%.')
    p.body('A 16-unit policy observed only the CNN confidence. We trained it with REINFORCE on 473 holdout images for 250 epochs using Adam at 0.01 and entropy weight 0.01. A separate search over 101 confidence thresholds selected 0.91 on holdout. We evaluated all rules on 710 validation images per seed.')
    p.sub('Fixed charges during policy comparison')
    p.data(t['routing'], ['Always ResNet'], row = 18, size = 9)
    p.body('The table uses measured model medians as fixed costs. ResNet and review are mean action shares. The CNN takes the remainder. The oracle knows the labels, so its reward gives an upper bound. Universal review beats the CNN on reward but provides zero automatic coverage and zero textile recall.')
    p.sub('Measured replay on the MSI Core i7-12700H')
    p.data(t['replay'], ['Always ResNet'], row = 18, size = 9)
    p.body('At batch one and one thread, the learned policy ran both models for every input. Direct ResNet produced the same labels, used 4.35 ms less on average across seed medians and earned more reward. Review timing excludes the human response. These measurements compare routing paths on the MSI. The formal budget names a different CPU.')

    p.heading('Compression and cost', 'Evidence    Notebook 05, reproduction d4a13f913378 and reference CPU run 20261213T072227Z')
    p.sub('Distillation lost the rare class')
    p.body('A randomly initialized small student learned from the full ResNet teacher at temperature 4 with equal weights for the soft target and label losses. Its labels-only control used paired initial weights. Both used ten epochs, two seed-0 learning rates and the selected rate of 0.001. The distilled student found zero textiles in every seed.')
    p.body('Dynamic INT8 converted only the linear head. Static INT8 used five training batches to calibrate activations and compared one weight scale per tensor with separate scales per channel. We use the independent reproduction throughout this comparison.')
    p.data(t['compression'], ['INT8 per channel'], row = 18, size = 9)
    p.sub('Reference measurements on the Intel Core Ultra 7 155U')
    p.body('The Windows 11 laptop had 32 GB RAM. Each fresh process ran one CPU thread at batch one, with 30 warm-ups and 300 timed inputs. Timing covered decoded RGB through preprocessing and decision. Disk access and image decoding were outside the timer.')
    p.data(t['costs'], ['INT8 per channel'], row = 21, size = 9)
    p.body('Latency columns average repeat statistics across two runs per seed. Peak RSS is the largest resident process measurement. The size limit covers serialized weights and buffers only. Passes use the slower repeat for each limit and the reproduced validation recall on the MSI.')
    p.body('Per-channel INT8 cut state by about 75% and median latency by 65% against FP32. Seed 0 still missed recall. One dynamic INT8 prediction differed on the same plastic image in both CPU repeats. These checks cover a subset. Only the final weighted model received full validation on the reference machine.')

    p.heading('Trust', 'Evidence    Notebook 06, original stress tests, weighted reference validation and frozen test audit')
    p.sub('Calibration and the cost of a missed textile')
    p.body('For each seed we minimized negative log likelihood on holdout using a positive temperature. On reference validation, mean expected calibration error (ECE, 15 equal-width bins) fell from 11.15% to 3.95%. Scaling alone preserves the top class. Correcting a textile miss earns five reward points versus three for a typical error. We therefore multiplied the calibrated textile score by 5/3 for label selection only. ECE describes the underlying probabilities.')
    p.data(t['policies'], ['Weighted'], row = 17)
    p.body('The first two rows use 47 validation textiles and 663 negatives. The test row uses 50 and 670. The weighted rule recovered nine validation decisions and added nine false alarms across the three runs. Each run evaluated the same images.')
    p.sub('The gain came from images outside the lowest contrast fifth')
    p.data(t['contrast'], ['Test, low'], row = 18, size = 9)
    p.body('The Others column counts non-textiles for the false-positive rate (FPR). The original decision also found 3, 4 and 3 low-contrast validation textiles. The audit covers all nine classes in both groups. Small denominators make these findings descriptive.')
    p.sub('Stress tests on the original full model')
    p.data(t['shifts'], ['Noise'], row = 17)
    p.body('We multiplied brightness by 0.60, blurred with a 7 × 7 Gaussian kernel (sigma 1.5) or added Gaussian noise (sigma 0.08 on unit RGB). Noise reduced recall most. No refitting followed.')
    p.body('We compared maximum absolute input gradients with the same target after randomizing weights. Median map correlations across four examples per ResNet seed were 0.034, 0.016 and -0.026. The maps responded to the weights. This cannot establish that the network used the right material cues.')

    p.heading('The decision', 'Evidence    Master notebook §7.1, candidate_budget.csv and candidate_summary.csv')
    p.sub('Use weighted FP32 for a supervised classroom prototype')
    p.body('The weighted ResNet-18 was the only candidate to meet every limit in all three seeds with full reference validation. It suggests a label directly. The operator retains control. The learned router does not enter the recommended pipeline.')
    p.data(t['budget'], ['Weighted FP32'], row = 16.5, size = 9)
    p.body('Mean and Min are validation textile recall across seeds. MB is maximum saved state. Median and P95 are the highest observed repeat values in ms. Passes require recall of at least 70%, state at most 50 MB, median at most 25 ms and p95 at most 50 ms in the same seed.')
    p.body('Partial means MSI recall plus reference timing on a subset. Missing means no complete reference timing and size comparison for that path. The oracle needs true labels and cannot serve as a candidate. Router measurements on the MSI appear on page 5.')
    p.body('The strongest reason to decline deployment is the failure on difficult images. A fast, confident error can send a textile to the wrong stream. The aggregate budget does not protect the operator from that risk.')

    p.heading('Limitations', 'Evidence    Reference benchmark repeats, frozen candidate at 63ca927 and test campaign d4a13f913378')
    p.sub('The test set checks one frozen choice')
    p.body('We fixed the model, three seed artifacts, temperatures and decision rule before test. Each run used the same 720 images. No test result selected a seed. The 70% criterion applied to validation. We also checked it on test without changing the policy.')
    p.data(t['test'], row = 24, size = 9.5)
    p.body('Mean accuracy reached 82.78% ± 1.84 points, macro F1 83.05% ± 1.48 and textile recall 76.67% ± 2.31. Mean ECE fell from 11.13% to 3.30%. Every Wilson interval extends below 70%. Three training runs do not turn 50 textiles into 150 independent observations.')
    p.sub('Why we retained the slowest result')
    p.data(t['timing'], row = 21)
    p.body('Across the six repeats the mean median was 10.00 ms and mean p95 was 12.86 ms. The first repeat was slower. Its cause is unknown. Even that run passed both limits. The weighted benchmark included scaling and the final decision. The reference validation labels matched all 2,130 MSI decisions.')
    p.sub('What could change our recommendation')
    p.body('RealWaste photographs do not establish performance on a moving conveyor or at a new site. A single stress level cannot characterize the range of lighting or sensor failures. We measured one laptop configuration. The timer excludes disk, decoding and any human response. We did not measure the cost of handling extra false alarms.')
    p.body('Before field use, gather independent images from the proposed site, including more low-contrast textiles. Measure review workload and agree on acceptable false alarms. A weighted per-channel INT8 model could save memory, but it needs its own validation and a fresh independent test.')

    p.heading('Contributions and references', 'MVPs    AIGC 5500 Advanced Deep Learning, Humber Polytechnic, December 2026')
    p.sub('Team responsibilities')
    p.body('Daniel Castillo led preparation, the baseline and scratch CNN, the trust audit, reference integration, final evaluation and the master notebook. Abhi Patel implemented adaptation and its random control. Bryan Jacome developed the generator and augmentation study. Nouroz Ali owned the decision layer and Daniel integrated the corrected split protocol. Eric Ly developed compression and cost experiments. Daniel reproduced the deployment comparison and consolidated the reference runs.')
    p.sub('Data, checkpoint and implementation')
    p.body('RealWaste. UCI Machine Learning Repository. doi.org/10.24432/C5SS4G. CC BY 4.0. The team resized the images, assembled comparison grids and generated the sample and saliency figures.')
    p.body('Humber Polytechnic. AIGC 5500 final project brief and starter repository. We adapted Module 07 generator and evaluation code, including Kynkaanniemi et al. (2019), Improved Precision and Recall Metric for Assessing Generative Models. PyTorch and torchvision documentation and implementation, including ResNet18_Weights.IMAGENET1K_V1, quantization and training APIs. docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html')
    p.body('Python, Jupyter, NumPy, pandas, SciPy, scikit-learn, Pillow, psutil, Matplotlib and ReportLab support execution, measurement and reporting. The repository pins the review environment and records the original run environments separately.')
    p.sub('Methods')
    p.body('He et al. (2016). Deep Residual Learning for Image Recognition. CVPR. Hu et al. (2022). LoRA: Low-Rank Adaptation of Large Language Models. ICLR. We applied the low-rank idea to convolutional weights.')
    p.body('Loshchilov and Hutter (2019). Decoupled Weight Decay Regularization. ICLR. Kingma and Welling (2014). Auto-Encoding Variational Bayes. ICLR. Williams (1992). Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine Learning 8.')
    p.body('Hinton et al. (2015). Distilling the Knowledge in a Neural Network. arXiv:1503.02531. Guo et al. (2017). On Calibration of Modern Neural Networks. ICML. Wilson (1927). Probable inference, the law of succession, and statistical inference. JASA 22.')
    p.body('Simonyan et al. (2014). Deep Inside Convolutional Networks. arXiv:1312.6034. Adebayo et al. (2018). Sanity Checks for Saliency Maps. NeurIPS. Heusel et al. (2017). GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium. NeurIPS. Our feature distance uses the team CNN.')
    p.sub('Assistance')
    p.body('OpenAI ChatGPT assisted with code, debugging, checks, integration, drafting and presentation materials. Anthropic Claude supported initial adaptation work. The component notebooks document additional assistance. The measurements come from the team runs.')
    if p.y > 754:
        raise ValueError(f'References exceed page at {p.y}')
    p.pdf.save()


def artwork(root):
    results = Path(root) / 'results'
    figures = results / 'generated_data/study_493a7b9b36b1754c/figures'
    return {
        'neighbors': figures / 'nearest_training_neighbors.png',
        'samples': figures / 'class_conditional_samples.png',
        'saliency': results / 'trust/study_018c41c15ce356ff/saliency_full_depth_dependent_0.png',
        'pairs': results / 'data_audit/reviewed_pairs.png',
    }


class Slides(Page):
    """Lay out the 16:9 PDF for a single presenter and a full-screen recording."""

    def heading(self, title, subtitle, source):
        self.start()
        self.text(40, 60, title, 32, INK, True)
        if title.endswith('.') or stringWidth(title, BOLD, 32) > 880:
            raise ValueError(title)
        self.paragraph(40, 98, subtitle, 880, 19, MUTED)
        self.text(40, 516, 'Source: ' + source, 11, MUTED)
        self.text(920, 516, str(self.number), 12, TEAL, True, True)

    def takeaway(self, text):
        if self.paragraph(40, 449, text, 870, 19, TEAL, True) > 504:
            raise ValueError(text)

    def evidence(self, frame, highlight = (), size = 17, row = 37):
        top = 144 + (260 - (len(frame) + 1) * row) / 2
        self.table(frame, 40, top, 880, row, size, highlight)

    def comparison(self, frame, focus, latency = False):
        """Keep common scales for recall and include counts for the three runs."""
        headings = ('Median latency', 'P95', 'Reward') if latency else (
            'Mean textile recall', 'Hits by seed', 'Macro F1',
        )
        self.text(40, 161, str(frame.columns[0]), 17, MUTED, True)
        self.text(265, 161, headings[0], 17, MUTED, True)
        self.text(780, 161, headings[1], 17, MUTED, True, True)
        self.text(915, 161, headings[2], 17, MUTED, True, True)
        step = 230 / len(frame)
        for index, record in enumerate(frame.to_dict(orient = 'records')):
            name = record[frame.columns[0]]
            highlight = name == focus
            if latency:
                value = float(record['Median ms'])
                label = f'{value:.3f} ms'
                proportion = value / 16
                other = record['P95 ms'] + ' ms'
                score = record['Mean ± SD'].split()[0]
            else:
                value = float(record['Recall ± SD'].split()[0])
                label = f'{value:.2f}%'
                proportion = value / 100
                other = record['Hits of 47']
                score = record['F1 ± SD'].split()[0] + '%'
            if not 0 <= proportion <= 1:
                raise ValueError(f'Outside chart scale on page {self.number}')
            y = 183 + step * (index + 0.5)
            color = TEAL if highlight else INK
            self.text(40, y, str(name), 18, color, highlight)
            self.pdf.setFillColor(HexColor('#E0ECEE'))
            self.pdf.rect(265, self.h - y - 3, 254, 19, stroke = 0, fill = 1)
            self.pdf.setFillColor(HexColor(TEAL if highlight else '#70939C'))
            self.pdf.rect(265, self.h - y - 3, 254 * proportion, 19, stroke = 0, fill = 1)
            self.text(636, y, label, 19, color, True, True)
            self.text(780, y, str(other), 18, color, highlight, True)
            self.text(915, y, score, 18, color, highlight, True)

    def finding(self, x, y, name, detail, width = 425):
        self.text(x, y, name, 23, TEAL, True)
        self.paragraph(x, y + 32, detail, width, 18)


def slides(folder, t, art):
    p = Slides(folder / 'Slides.pdf', (960, 540), 'Sort or Escalate | Team MVPs')
    p.start(INK)
    # Textile Trash 110 is the real input in row three of the saliency evidence.
    p.picture(art['saliency'], 480, 0, 480, 540, (32, 834, 280, 315))
    p.text(38, 55, 'HUMBER     /     AIGC 5500     /     MVPs', 13, MINT, True)
    p.text(38, 222, 'Sort or Escalate', 51, WHITE, True)
    p.paragraph(38, 273, 'Reliable waste classification under a laptop CPU budget', 398, 25, WHITE)
    p.text(38, 422, 'Team leader: Daniel Castillo', 20, MINT, True)
    p.text(38, 451, 'Presenter: Eric Ly', 20, MINT, True)
    p.text(38, 503, 'Image: RealWaste, Textile Trash 110, CC BY 4.0', 11, WHITE)

    p.heading('What would a sorting operator need?', 'The system has to recognize textiles while it runs on a laptop CPU', 'MVPs, approved client brief and December clarifications')
    p.text(40, 235, '33 of 47', 68, TEAL, True)
    p.paragraph(40, 278, 'Minimum textile hits for each seed to reach 70% on validation. A referral counts as a miss.', 392, 21)
    p.finding(505, 186, 'Response time', 'At most 25 ms for the median and 50 ms for the 95th percentile.')
    p.finding(505, 320, 'Model size', 'At most 50 decimal MB for all saved inference weights and buffers.')
    p.takeaway('We checked the same limits for each of three training seeds.')

    p.heading('Four splits kept the final test separate', 'RealWaste contains 4,752 photographs across nine material classes', 'UCI RealWaste, MVPs preparation audit')
    p.evidence(t['splits'], ['Validation'], 19, 46)
    p.takeaway('We excluded one repeated photograph and held back 70 training textiles to study scarcity.')

    p.heading('The small CNN missed most textiles', 'Validation hits out of 47 textiles follow seed order 0, 1 and 2. The scale spans 0 to 100%.', 'MVPs, foundations and paired warm-up ablation')
    p.comparison(t['foundations'], 'Scratch CNN')
    p.takeaway('Removing warm-up changed macro F1 slightly. Textile hits stayed at seven, seven and four.')

    p.heading('Full fine-tuning helped most', 'We compared three ways to adapt ImageNet weights against a randomly initialized ResNet-18', 'MVPs, ResNet-18 adaptation study')
    p.evidence(t['adaptation'], ['Full FP32'], 17, 45)
    p.takeaway('The mean cleared 70% recall. Seed 0 still fell two textiles short.')

    p.heading('Fewer trainable weights did not save time', 'Ten epochs on an NVIDIA GeForce RTX 3060 Laptop GPU', 'MVPs, adaptation training logs')
    p.evidence(t['training'], ['Low-rank adapters'], 18, 44)
    p.takeaway('Low-rank adapters updated about 2.5% as many parameters as full fine-tuning. The merged model still occupied about 45 MB.')

    p.heading('What did the generator learn?', 'The top row shows synthetic textiles. Each image below is its closest training example.', 'MVPs, conditional VAE study, seed 0. Training photographs from UCI RealWaste, CC BY 4.0')
    p.picture(art['neighbors'], 42, 133, 876, 275)
    p.takeaway('Three of 360 samples triggered the similarity check. The closest training examples for those three came from glass and plastic.')

    p.heading('Repeating real textiles helped more', 'The two expanded training sets each added 120 textiles to the same CNN experiment', 'MVPs, generated-data study and paired CPU controls')
    p.comparison(t['generation'], 'Repeat real')
    p.takeaway('Repetition also raised false textile calls from 2, 3 and 0 to 12, 15 and 15. None of these runs reached the recall target.')

    p.heading('The router always called ResNet-18', 'We fitted the policy and confidence threshold on holdout. These validation rewards use fixed charges.', 'MVPs, validation routing comparison. The oracle has access to labels.')
    p.evidence(t['routing'][['Policy', 'Mean ± SD', 'ResNet', 'Review', 'Recall']], ['Learned router'], 18, 38)
    p.takeaway('The policy paid for the CNN on every input without finding a useful shortcut.')

    p.heading('Direct prediction saved 4.35 ms', 'Mean seed timings on the MSI Core i7-12700H, including both models when the router escalated', 'MVPs, measured decision paths on the MSI. Review time excludes a human response.')
    p.comparison(t['replay'], 'Learned router', latency = True)
    p.takeaway('The learned policy produced the same labels as direct ResNet-18. The extra inference reduced its reward.')

    p.heading('Distillation missed every textile', 'The small student saw soft teacher targets and hard labels. Its control saw labels alone.', 'MVPs, independent compression reproduction')
    p.comparison(t['compression'].iloc[:3], 'Distilled student')
    p.takeaway('The student saved space, but its 0.39 MB state came with zero textile hits in every seed.')

    p.heading('Per-channel INT8 was fast and compact', 'Intel Core Ultra 7 155U, batch one, one thread. Latency averages two repeats for each seed.', 'MVPs, reference CPU benchmark. RSS measures the whole process.')
    p.evidence(t['costs'].iloc[[0, 3, 4, 5]], ['INT8 per channel'], 17, 44)
    p.takeaway('Per-channel INT8 found 31, 35 and 35 textiles. The first seed fell short despite the savings.')

    p.heading('A cost-sensitive decision recovered textiles', 'Temperature scaling reduced validation calibration error from 11.15% to 3.95%', 'MVPs, full reference validation. FPR uses 663 non-textiles per seed.')
    p.evidence(t['policies'].iloc[:2], ['Weighted'], 17, 58)
    p.takeaway('Weighting the textile score by 5/3 recovered nine decisions and added nine false alarms across the three runs.')

    p.heading('Noise exposed the largest weakness', 'We changed one image property at a time in the original validation study', 'MVPs, original weighted ResNet-18 stress tests, 47 validation textiles')
    p.comparison(t['shifts'], 'Noise')
    p.takeaway('Noise reduced textile recall by 53.19 percentage points. We tested one severity per change.')

    p.heading('Do these maps depend on learned weights?', 'We held the target class fixed and randomized the network weights', 'MVPs, gradient audit, seed 0. Input photographs from UCI RealWaste, CC BY 4.0')
    p.picture(art['saliency'], 37, 172, 489, 309, (8, 815, 1244, 712))
    for x, label in [(46, 'Textile'), (211, 'Trained'), (389, 'Randomized')]:
        p.text(x, 163, label, 17, TEAL, True)
    p.finding(553, 187, 'A change in the map', 'Each seed covers four examples. Median map correlations ranged from -0.026 to 0.034 for ResNet-18.', 348)
    p.finding(553, 340, 'A limit on interpretation', 'The maps respond to trained weights. They cannot tell us whether the model recognized fabric or relied on the background.', 348)

    p.heading('Only weighted FP32 cleared all three seeds', 'Mean and minimum textile recall, maximum state in MB and slowest repeat times in ms', 'MVPs, master budget table. Full reference validation for weighted FP32. Other rows use MSI recall and reference timing.')
    p.table(t['budget'].iloc[:7, [0, 1, 2, 3, 4, 5, 7]], 40, 138, 880, 35, 17, ['Weighted FP32'])
    p.takeaway('Limits per seed were 70% recall, 50 MB, 25 ms median and 50 ms p95.')

    p.heading('Other candidates missed the recall target', 'The same limits apply to the random control, students and quantized models', 'MVPs, master budget table. MSI validation recall with reference CPU subset timing.')
    p.evidence(t['budget'].iloc[7:13, [0, 1, 2, 3, 4, 5, 7]], ['INT8 per channel'], 17, 38)
    p.takeaway('Two quantized models passed the numerical checks in two seeds. Neither passed all three.')

    p.heading('Nine paths lack a full reference benchmark', 'Their recall is known. The reference costs for these specific paths remain unverified.', 'MVPs, master budget table. The label-aware oracle cannot serve as a deployment candidate.')
    for i, part in enumerate((t['budget'].iloc[13:17], t['budget'].iloc[17:])):
        p.table(part[['Candidate', 'Mean', 'Min']], 40 + 455 * i, 150, 420, 42, 17)
    p.takeaway('An unmeasured cost cannot establish a pass. The two tables show mean and minimum validation textile recall.')

    p.heading('The frozen rule found 37 to 39 of 50 textiles', 'We evaluated all three frozen seeds on the same 720 test images', 'MVPs, frozen test campaign. Intervals describe uncertainty in textile recall within each seed.')
    p.evidence(t['test'], size = 17, row = 51)
    p.takeaway('Mean textile recall reached 76.67%. Every 95% Wilson interval still includes values below 70%.')

    p.heading('Low contrast remains a reason for caution', 'We defined the lowest fifth by grayscale contrast before looking at predictions', 'MVPs, material audits. The false-positive denominator counts other materials within the same group.')
    p.evidence(t['contrast'][['Split and contrast', 'Textiles', 'Hits', 'Recall', 'FPR']], ['Test, low'], 18, 45)
    p.takeaway('Only six test textiles had low contrast. One extra correct decision changes recall in that group by 16.7 points.')

    p.start(INK)
    p.text(40, 65, 'Our recommendation', 34, MINT, True)
    p.paragraph(40, 155, 'Use the weighted ResNet-18 in a supervised classroom trial.', 860, 40, WHITE, True)
    p.paragraph(40, 303, 'Keep the operator in control. Before field use, measure false alarms and missed textiles with new site images, especially under low contrast and noise.', 827, 23, WHITE)
    p.text(40, 514, 'Source: MVPs, final model card and reference validation', 11, MINT)

    p.heading('Questions from a sorting operator', 'What would change the decision?', 'MVPs, signed scope, frozen candidate record and material audits')
    for y, question, answer in [
        (169, 'Did you choose the limits after seeing results?', 'The brief set the limits before the comparisons. We kept the slowest repeat.'),
        (288, 'Did the test set influence model selection?', 'We froze the model and decision rule before opening the 720 test images.'),
        (407, 'Why keep the larger model?', 'The smaller options missed textiles. A weighted INT8 version still needs a fair trial.'),
    ]:
        p.finding(40, y, question, answer, 880)
    p.pdf.save()


def build_pdfs(root, folder, tables):
    folder.mkdir(exist_ok = True, parents = True)
    art = artwork(root)
    report(folder, tables, art)
    slides(folder, tables, art)
