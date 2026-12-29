using Microsoft.AspNetCore.Components;

namespace NeuralNetworkLab.Components.Controls;

/// <summary>
/// A component that follows something changing in the background. It looks a few times a second and redraws only when
/// there's something new, so fast training can't flood the UI.
/// </summary>
public abstract class LiveComponent : ComponentBase, IDisposable
{
    private readonly CancellationTokenSource _closed = new();
    private object? _drawn;
    private bool _preparing;

    /// <summary>Whether what is on screen is the latest there is. For tests, which would otherwise have to guess how long to wait.</summary>
    internal bool IsUpToDate => !_preparing && Equals(Watched, _drawn);

    /// <summary>What's being followed. Compared with <see cref="object.Equals(object?)"/>.</summary>
    protected abstract object? Watched { get; }

    protected virtual TimeSpan Every => TimeSpan.FromMilliseconds(70);

    /// <summary>Slow work (such as drawing pictures) before a redraw. Use Task.Run to keep it off the UI thread.</summary>
    protected virtual Task PrepareAsync() => Task.CompletedTask;

    protected override async Task OnAfterRenderAsync(bool firstRender)
    {
        if (!firstRender)
        {
            return;
        }

        using var timer = new PeriodicTimer(Every);
        try
        {
            do
            {
                await RefreshAsync();
            }
            while (await timer.WaitForNextTickAsync(_closed.Token));
        }
        catch (OperationCanceledException)
        {
            // the page closed
        }
    }

    private async Task RefreshAsync()
    {
        var now = Watched;
        if (Equals(now, _drawn))
        {
            return;
        }

        _drawn = now;
        _preparing = true;
        try
        {
            await PrepareAsync();
            _preparing = false;
            if (!_closed.IsCancellationRequested)
            {
                StateHasChanged();
            }
        }
        catch (Exception e) when (e is not OperationCanceledException)
        {
            await DispatchExceptionAsync(e); // to the error boundary
        }
    }

    public virtual void Dispose()
    {
        _closed.Cancel();
        GC.SuppressFinalize(this);
    }
}
