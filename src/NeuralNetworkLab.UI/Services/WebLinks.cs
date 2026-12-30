using System.ComponentModel;
using System.Diagnostics;

namespace NeuralNetworkLab.Services;

/// <summary>Opens web pages in the person's own browser. A plain link would open inside the app's window, with no way back.</summary>
public class WebLinks
{
    /// <summary>Whether it could be opened.</summary>
    public virtual bool Open(string address)
    {
        try
        {
            using var browser = Process.Start(new ProcessStartInfo(address) { UseShellExecute = true });
            return true;
        }
        catch (Exception e) when (e is Win32Exception or InvalidOperationException or PlatformNotSupportedException)
        {
            return false; // no browser: the address is on the Settings page to copy
        }
    }
}
