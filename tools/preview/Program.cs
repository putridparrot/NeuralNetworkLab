using NeuralNetworkLab;
using NeuralNetworkLab.Components;
using NeuralNetworkLab.Preview;
using NeuralNetworkLab.Services;

// The app's own UI on http://127.0.0.1:5210, without the desktop window. For one person: everyone connected shares
// the same experiment. Shots.RunAsync (dotnet run -- --shots <folder>) drives it in headless Edge and saves pictures.
var port = int.Parse(Environment.GetEnvironmentVariable("PREVIEW_PORT") ?? "5210"); // the browser is driven on the next one up
if (args is ["--icons", var icons, ..])
{
    await Icons.MakeAsync(Path.GetFullPath(icons), port + 1);
    return 0;
}

var address = $"http://127.0.0.1:{port}";
var shots = args is ["--shots", var folder, ..] ? folder : null;

var builder = WebApplication.CreateBuilder(new WebApplicationOptions { EnvironmentName = "Development" });
builder.WebHost.UseStaticWebAssets();
builder.WebHost.UseUrls(address);
builder.Logging.SetMinimumLevel(LogLevel.Warning);
builder.Services.AddRazorComponents().AddInteractiveServerComponents();
var data = Path.Combine(Path.GetTempPath(), "neuralnetworklab-preview"); // not your own settings
if (shots is not null)
{
    Directory.CreateDirectory(data);
    File.Delete(Path.Combine(data, "digits.json")); // drawings from the last run would be in the pictures
}

builder.Services.AddNeuralNetworkLabUI(data);

var app = builder.Build();
app.UseStaticFiles();
app.UseAntiforgery();
app.MapStaticAssets();
app.MapRazorComponents<App>().AddInteractiveServerRenderMode().AddAdditionalAssemblies(typeof(Routes).Assembly);

if (shots is null)
{
    app.Services.GetRequiredService<TrainingKeeper>().Start();
    Console.WriteLine($"Open {address}");
    app.Run();
    return 0;
}

await app.StartAsync();
var failures = await Shots.RunAsync(address, port + 1, Path.GetFullPath(shots), args.Skip(2).ToHashSet());
await app.StopAsync();
return failures;
