using MedVisionAI.Models;
using Newtonsoft.Json;
using Newtonsoft.Json.Linq;


namespace MedVisionAI.Utils
{
    public static class SeriesUploadServer
    {
        public static async Task<Dictionary<string, AIResult>> UploadServer(string pathZip, string url)
        {
            using var client = new HttpClient();
            using var form = new MultipartFormDataContent
            {
                { new ByteArrayContent(File.ReadAllBytes(pathZip)), "file", Path.GetFileName(pathZip) }
            };
            var response = await client.PostAsync(url, form);
            var json = await response.Content.ReadAsStringAsync();

            var serverResults = JsonConvert.DeserializeObject<JToken>(json)!;
            if(serverResults.Type == JTokenType.String)
            {
                throw new Exception(serverResults.ToString());
            }
            else
            {
                return serverResults.ToObject<Dictionary<string, AIResult>>()!;
            }
        }
    }
}
