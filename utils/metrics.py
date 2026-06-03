import torch


def dice_score(
    logits,
    targets,
    threshold=0.5,
    smooth=1e-6
):
    """
    Computes Dice Score.
    """

    probs = torch.sigmoid(logits)

    preds = (probs > threshold).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()

    dice = (
        2.0 * intersection + smooth
    ) / (
        preds.sum() + targets.sum() + smooth
    )

    return dice.item()


def iou_score(
    logits,
    targets,
    threshold=0.5,
    smooth=1e-6
):
    """
    Computes IoU (Jaccard Index).
    """

    probs = torch.sigmoid(logits)

    preds = (probs > threshold).float()

    preds = preds.view(-1)
    targets = targets.view(-1)

    intersection = (preds * targets).sum()

    union = (
        preds.sum()
        + targets.sum()
        - intersection
    )

    iou = (
        intersection + smooth
    ) / (
        union + smooth
    )

    return iou.item()


def pixel_accuracy(
    logits,
    targets,
    threshold=0.5
):
    """
    Computes pixel-wise accuracy.
    """

    probs = torch.sigmoid(logits)

    preds = (probs > threshold).float()

    correct = (preds == targets).sum()

    total = targets.numel()

    accuracy = correct.float() / total

    return accuracy.item()


@torch.no_grad()
def evaluate_batch(
    logits,
    targets
):
    """
    Computes all metrics for a batch.
    """

    return {
        "dice": dice_score(
            logits,
            targets
        ),
        "iou": iou_score(
            logits,
            targets
        ),
        "accuracy": pixel_accuracy(
            logits,
            targets
        )
    }


class AverageMeter:
    """
    Tracks average metric value.
    """

    def __init__(self):
        self.reset()

    def reset(self):
        self.sum = 0.0
        self.count = 0

    def update(
        self,
        value,
        n=1
    ):
        self.sum += value * n
        self.count += n

    @property
    def avg(self):

        if self.count == 0:
            return 0.0

        return self.sum / self.count