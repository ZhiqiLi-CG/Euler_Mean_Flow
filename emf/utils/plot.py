import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_loss_curve(tr_loss, save_path, logscale=True):
    fig, ax = plt.subplots()
    if logscale:
        ax.semilogy(tr_loss, label='tr')
    else:
        ax.plot(tr_loss, label='tr')
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(loc='upper right')
    plt.savefig(save_path)
    plt.close(fig)
