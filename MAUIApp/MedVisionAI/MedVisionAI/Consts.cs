namespace MedVisionAI
{
    public class Consts
    {
        public readonly static Dictionary<string, string> Servers = new()
        {
            { "Тестовый", "http://med-vision-ai-debug.ru.tuna.am/upload" }
        };

        public static readonly FilePickerFileType Zip = new FilePickerFileType(
            new Dictionary<DevicePlatform, IEnumerable<string>>
            {
                            { DevicePlatform.iOS, new[] { "com.pkware.zip-archive" } },
                            { DevicePlatform.Android, new[] { "application/zip" } },
                            { DevicePlatform.WinUI, new[] { ".zip" } },
                            { DevicePlatform.MacCatalyst, new[] { "zip" } },
            });

        public readonly static string PathStorageFolder = FileSystem.AppDataDirectory;
    }
}
