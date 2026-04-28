package com.example.lab12backend;

import jakarta.servlet.ServletException;
import jakarta.servlet.annotation.WebServlet;
import jakarta.servlet.http.HttpServlet;
import jakarta.servlet.http.HttpServletRequest;
import jakarta.servlet.http.HttpServletResponse;

import org.json.JSONArray;
import org.json.JSONObject;

import java.io.IOException;
import java.io.PrintWriter;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.time.Instant;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.UUID;

@WebServlet(urlPatterns = {"/", "/transfer", "/predict"})
public class PredictServlet extends HttpServlet {

    private CloudantRest cloudant;

    @Override
    public void init() throws ServletException {
        String url = System.getenv("CLOUDANT_URL");
        String apiKey = System.getenv("CLOUDANT_APIKEY");
        String dbName = System.getenv("CLOUDANT_DB");

        if (url == null || apiKey == null || dbName == null) {
            throw new ServletException("Missing CLOUDANT_URL, CLOUDANT_APIKEY, or CLOUDANT_DB environment variable.");
        }

        cloudant = new CloudantRest(url, apiKey, dbName);
    }

    @Override
    protected void doGet(HttpServletRequest request, HttpServletResponse response) throws IOException {
        String path = request.getServletPath();

        if ("/transfer".equals(path)) {
            handleTransfer(request, response);
        } else if ("/predict".equals(path)) {
            handlePredict(request, response);
        } else {
            response.setContentType("text/plain");
            response.setCharacterEncoding("UTF-8");
            response.getWriter().println("ELEC2216 Lab 12 backend is running.");
            response.getWriter().println("Use /transfer?source=mobile&x=1&y=2&z=3");
            response.getWriter().println("Use /predict?w=10&n=5");
        }
    }

    private void handleTransfer(HttpServletRequest request, HttpServletResponse response) throws IOException {
        try {
            String source = getString(request, "source", "unknown");
            double x = getDouble(request, "x");
            double y = getDouble(request, "y");
            double z = getDouble(request, "z");

            long now = System.currentTimeMillis();

            // Timestamp inside _id helps _all_docs descending fetch the newest readings first.
            String id = "reading:" + now + ":" + UUID.randomUUID();

            JSONObject doc = new JSONObject();
            doc.put("_id", id);
            doc.put("type", "reading");
            doc.put("source", source);
            doc.put("createdAt", Instant.now().toString());
            doc.put("timestampMs", now);
            doc.put("x", x);
            doc.put("y", y);
            doc.put("z", z);

            JSONObject saved = cloudant.saveDocument(id, doc);

            JSONObject reply = new JSONObject();
            reply.put("ok", true);
            reply.put("message", "Reading saved to Cloudant.");
            reply.put("id", id);
            reply.put("source", source);
            reply.put("x", x);
            reply.put("y", y);
            reply.put("z", z);
            reply.put("cloudant", saved);

            sendJson(response, reply);

        } catch (Exception e) {
            sendError(response, e);
        }
    }

    private void handlePredict(HttpServletRequest request, HttpServletResponse response) throws IOException {
        try {
            int w = getInt(request, "w", 10);
            int n = getInt(request, "n", 5);

            if (w < 3) {
                throw new IllegalArgumentException("Window size W must be at least 3.");
            }

            if (n < 1) {
                throw new IllegalArgumentException("Prediction time N must be at least 1.");
            }

            List<Reading> latest = cloudant.fetchLatestReadings(Math.max(w * 3, w + 10));

            if (latest.size() < w) {
                throw new IllegalArgumentException(
                        "Not enough readings. Need W = " + w + ", but found " + latest.size()
                );
            }

            List<Reading> window = new ArrayList<>(latest.subList(0, w));

            // Records are fetched newest first, so reverse to oldest -> newest for regression.
            Collections.reverse(window);

            double[] x = new double[w];
            double[] y = new double[w];
            double[] z = new double[w];
            double[] t = new double[w];

            for (int i = 0; i < w; i++) {
                Reading r = window.get(i);
                t[i] = i;
                x[i] = r.x;
                y[i] = r.y;
                z[i] = r.z;
            }

            // Multiple linear regression: y = b0 + b1*x + b2*z
            double[] beta = fitMultipleRegressionXZ(x, z, y);

            // Predict future x and z using simple regression against time.
            SimpleLine xLine = fitSimpleLine(t, x);
            SimpleLine zLine = fitSimpleLine(t, z);

            double futureT = (w - 1) + n;
            double predictedX = xLine.predict(futureT);
            double predictedZ = zLine.predict(futureT);

            double predictedY = beta[0] + beta[1] * predictedX + beta[2] * predictedZ;

            JSONObject reply = new JSONObject();
            reply.put("ok", true);
            reply.put("windowSizeW", w);
            reply.put("predictionTimeN", n);
            reply.put("futureTimeIndex", futureT);
            reply.put("predictedX", predictedX);
            reply.put("predictedZ", predictedZ);
            reply.put("predictedY", predictedY);

            JSONObject model = new JSONObject();
            model.put("equation", "y = b0 + b1*x + b2*z");
            model.put("b0", beta[0]);
            model.put("b1_x", beta[1]);
            model.put("b2_z", beta[2]);
            model.put("x_time_equation", "x = c0 + c1*t");
            model.put("x_c0", xLine.intercept);
            model.put("x_c1", xLine.slope);
            model.put("z_time_equation", "z = d0 + d1*t");
            model.put("z_d0", zLine.intercept);
            model.put("z_d1", zLine.slope);

            reply.put("model", model);

            sendJson(response, reply);

        } catch (Exception e) {
            sendError(response, e);
        }
    }

    private static double[] fitMultipleRegressionXZ(double[] x, double[] z, double[] y) {
        int n = y.length;

        double[][] xtx = new double[3][3];
        double[] xty = new double[3];

        for (int i = 0; i < n; i++) {
            double[] row = {1.0, x[i], z[i]};

            for (int a = 0; a < 3; a++) {
                xty[a] += row[a] * y[i];

                for (int b = 0; b < 3; b++) {
                    xtx[a][b] += row[a] * row[b];
                }
            }
        }

        // Small ridge value reduces singular-matrix errors if x and z are too similar.
        for (int i = 0; i < 3; i++) {
            xtx[i][i] += 1e-8;
        }

        return solveLinearSystem(xtx, xty);
    }

    private static SimpleLine fitSimpleLine(double[] x, double[] y) {
        int n = x.length;

        double sumX = 0;
        double sumY = 0;

        for (int i = 0; i < n; i++) {
            sumX += x[i];
            sumY += y[i];
        }

        double meanX = sumX / n;
        double meanY = sumY / n;

        double ssx = 0;
        double scxy = 0;

        for (int i = 0; i < n; i++) {
            ssx += (x[i] - meanX) * (x[i] - meanX);
            scxy += (x[i] - meanX) * (y[i] - meanY);
        }

        if (Math.abs(ssx) < 1e-12) {
            return new SimpleLine(meanY, 0);
        }

        double slope = scxy / ssx;
        double intercept = meanY - slope * meanX;

        return new SimpleLine(intercept, slope);
    }

    private static double[] solveLinearSystem(double[][] a, double[] b) {
        int n = b.length;
        double[][] m = new double[n][n + 1];

        for (int i = 0; i < n; i++) {
            System.arraycopy(a[i], 0, m[i], 0, n);
            m[i][n] = b[i];
        }

        for (int pivot = 0; pivot < n; pivot++) {
            int max = pivot;

            for (int row = pivot + 1; row < n; row++) {
                if (Math.abs(m[row][pivot]) > Math.abs(m[max][pivot])) {
                    max = row;
                }
            }

            double[] temp = m[pivot];
            m[pivot] = m[max];
            m[max] = temp;

            if (Math.abs(m[pivot][pivot]) < 1e-12) {
                throw new IllegalArgumentException("Regression matrix is singular. Collect more varied data.");
            }

            double divisor = m[pivot][pivot];

            for (int col = pivot; col <= n; col++) {
                m[pivot][col] /= divisor;
            }

            for (int row = 0; row < n; row++) {
                if (row != pivot) {
                    double factor = m[row][pivot];

                    for (int col = pivot; col <= n; col++) {
                        m[row][col] -= factor * m[pivot][col];
                    }
                }
            }
        }

        double[] result = new double[n];

        for (int i = 0; i < n; i++) {
            result[i] = m[i][n];
        }

        return result;
    }

    private static String getString(HttpServletRequest request, String name, String defaultValue) {
        String value = request.getParameter(name);

        if (value == null || value.trim().isEmpty()) {
            return defaultValue;
        }

        return value.trim();
    }

    private static double getDouble(HttpServletRequest request, String name) {
        String value = request.getParameter(name);

        if (value == null || value.trim().isEmpty()) {
            throw new IllegalArgumentException("Missing parameter: " + name);
        }

        return Double.parseDouble(value);
    }

    private static int getInt(HttpServletRequest request, String name, int defaultValue) {
        String value = request.getParameter(name);

        if (value == null || value.trim().isEmpty()) {
            return defaultValue;
        }

        return Integer.parseInt(value);
    }

    private static void sendJson(HttpServletResponse response, JSONObject json) throws IOException {
        response.setContentType("application/json");
        response.setCharacterEncoding("UTF-8");

        PrintWriter out = response.getWriter();
        out.print(json.toString(2));
        out.flush();
    }

    private static void sendError(HttpServletResponse response, Exception e) throws IOException {
        response.setStatus(400);

        JSONObject error = new JSONObject();
        error.put("ok", false);
        error.put("error", e.getMessage());

        sendJson(response, error);
    }

    static class Reading {
        double x;
        double y;
        double z;

        Reading(double x, double y, double z) {
            this.x = x;
            this.y = y;
            this.z = z;
        }
    }

    static class SimpleLine {
        double intercept;
        double slope;

        SimpleLine(double intercept, double slope) {
            this.intercept = intercept;
            this.slope = slope;
        }

        double predict(double x) {
            return intercept + slope * x;
        }
    }

    static class CloudantRest {
        private final String baseUrl;
        private final String apiKey;
        private final String dbName;

        private final HttpClient httpClient = HttpClient.newHttpClient();

        private String cachedToken = "";
        private long tokenExpiryMs = 0;

        CloudantRest(String baseUrl, String apiKey, String dbName) {
            this.baseUrl = removeTrailingSlash(baseUrl);
            this.apiKey = apiKey;
            this.dbName = dbName;
        }

        JSONObject saveDocument(String id, JSONObject doc) throws Exception {
            String token = getIamToken();

            String encodedId = URLEncoder.encode(id, StandardCharsets.UTF_8);
            URI uri = URI.create(baseUrl + "/" + dbName + "/" + encodedId);

            HttpRequest request = HttpRequest.newBuilder(uri)
                    .PUT(HttpRequest.BodyPublishers.ofString(doc.toString()))
                    .header("Authorization", "Bearer " + token)
                    .header("Content-Type", "application/json")
                    .build();

            HttpResponse<String> response =
                    httpClient.send(request, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IOException("Cloudant save failed: "
                        + response.statusCode() + " " + response.body());
            }

            return new JSONObject(response.body());
        }

        List<Reading> fetchLatestReadings(int limit) throws Exception {
            String token = getIamToken();

            URI uri = URI.create(baseUrl + "/" + dbName
                    + "/_all_docs?include_docs=true&descending=true&limit=" + limit);

            HttpRequest request = HttpRequest.newBuilder(uri)
                    .GET()
                    .header("Authorization", "Bearer " + token)
                    .build();

            HttpResponse<String> response =
                    httpClient.send(request, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IOException("Cloudant fetch failed: "
                        + response.statusCode() + " " + response.body());
            }

            JSONObject json = new JSONObject(response.body());
            JSONArray rows = json.getJSONArray("rows");

            List<Reading> readings = new ArrayList<>();

            for (int i = 0; i < rows.length(); i++) {
                JSONObject row = rows.getJSONObject(i);

                if (!row.has("doc")) {
                    continue;
                }

                JSONObject doc = row.getJSONObject("doc");

                if (!"reading".equals(doc.optString("type"))) {
                    continue;
                }

                if (doc.has("x") && doc.has("y") && doc.has("z")) {
                    readings.add(new Reading(
                            doc.getDouble("x"),
                            doc.getDouble("y"),
                            doc.getDouble("z")
                    ));
                }
            }

            return readings;
        }

        private String getIamToken() throws Exception {
            long now = System.currentTimeMillis();

            if (!cachedToken.isEmpty() && now < tokenExpiryMs - 60_000) {
                return cachedToken;
            }

            String form =
                    "grant_type=" + URLEncoder.encode(
                            "urn:ibm:params:oauth:grant-type:apikey",
                            StandardCharsets.UTF_8
                    )
                            + "&apikey=" + URLEncoder.encode(apiKey, StandardCharsets.UTF_8);

            HttpRequest request = HttpRequest.newBuilder(
                            URI.create("https://iam.cloud.ibm.com/identity/token"))
                    .POST(HttpRequest.BodyPublishers.ofString(form))
                    .header("Content-Type", "application/x-www-form-urlencoded")
                    .header("Accept", "application/json")
                    .build();

            HttpResponse<String> response =
                    httpClient.send(request, HttpResponse.BodyHandlers.ofString());

            if (response.statusCode() < 200 || response.statusCode() >= 300) {
                throw new IOException("IAM token request failed: "
                        + response.statusCode() + " " + response.body());
            }

            JSONObject json = new JSONObject(response.body());

            cachedToken = json.getString("access_token");
            long expirySeconds = json.optLong("expiration", (now / 1000) + 3600);
            tokenExpiryMs = expirySeconds * 1000;

            return cachedToken;
        }

        private static String removeTrailingSlash(String url) {
            if (url.endsWith("/")) {
                return url.substring(0, url.length() - 1);
            }

            return url;
        }
    }
}
