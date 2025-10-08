using FellowOakDicom;
using FellowOakDicom.Imaging;
using Microsoft.Extensions.Logging;
using SkiaSharp.Views.Maui.Controls.Hosting;
using CommunityToolkit.Maui;

namespace MedVisionAI
{
    public static class MauiProgram
    {
        public static MauiApp CreateMauiApp()
        {
            new DicomSetupBuilder().RegisterServices(s =>
            {
                s.AddFellowOakDicom();
                s.AddImageManager<SkiaSharpImageManager>(); // 👈 вот ключевая строка
            }).Build();
            var builder = MauiApp.CreateBuilder();
            builder.UseMauiApp<App>().ConfigureFonts(fonts =>
            {
                fonts.AddFont("OpenSans-Regular.ttf", "OpenSansRegular");
                fonts.AddFont("OpenSans-Semibold.ttf", "OpenSansSemibold");
            }).UseSkiaSharp().UseMauiCommunityToolkit();
            builder.Services.AddFellowOakDicom();
            builder.Services.AddImageManager<SkiaSharpImageManager>();
#if DEBUG
            builder.Logging.AddDebug();
#endif
            return builder.Build();
        }
    }
}