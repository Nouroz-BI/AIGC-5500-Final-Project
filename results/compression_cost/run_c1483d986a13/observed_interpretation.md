Distillation changed mean macro F1 by -0.0482 and Textile Trash recall by -0.1277 compared with the labels-only control.

The teacher's mean serialized state was 44.807 MB; the distilled student's was 0.390 MB.

dynamic_int8: state size 44.710 MB, median latency 5.971 ms (teacher 6.102 ms), macro F1 change +0.0000, seeds passing 2/3.

static_int8_per_tensor: state size 11.230 MB, median latency 2.004 ms (teacher 6.102 ms), macro F1 change -0.0151, seeds passing 1/3.

static_int8_per_channel: state size 11.319 MB, median latency 2.078 ms (teacher 6.102 ms), macro F1 change -0.0086, seeds passing 2/3.

Validation candidate for team review: none passes all limits on all seeds and fits the artifact-size limit. Final shipping decision requires the remaining team audits and final test evaluation.