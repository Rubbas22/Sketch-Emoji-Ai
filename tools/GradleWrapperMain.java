package org.gradle.wrapper;

import java.io.*;
import java.net.URL;
import java.nio.file.*;
import java.util.*;
import java.util.zip.*;

/**
 * Minimal source-included Gradle bootstrap for this self-contained starter.
 * This is NOT the official Gradle wrapper jar. It simply downloads Gradle from
 * the official distribution URL in gradle-wrapper.properties, caches and runs it.
 * Official Gradle wrapper may replace it via `gradle wrapper --gradle-version 8.7`.
 */
public final class GradleWrapperMain {
    public static void main(String[] args) throws Exception {
        String project = System.getProperty("user.dir");
        File propsPath = new File(project, "gradle/wrapper/gradle-wrapper.properties");
        Properties props = new Properties();
        try (InputStream in = new FileInputStream(propsPath)) { props.load(in); }
        String distUrl = props.getProperty("distributionUrl");
        if (distUrl == null || !distUrl.startsWith("https://services.gradle.org/distributions/")) {
            throw new IllegalArgumentException("Unexpected distribution URL: " + distUrl);
        }
        String fileName = distUrl.substring(distUrl.lastIndexOf('/') + 1);
        String version = fileName.replace("-bin.zip", "").replace("-all.zip", "");
        File home = new File(System.getProperty("user.home"), ".gradle/wrapper/dists/emoji-sketch-ai/" + version);
        File installation = new File(home, version);
        boolean windows = System.getProperty("os.name").toLowerCase(Locale.ROOT).contains("win");
        File exe = new File(installation, "bin/gradle" + (windows ? ".bat" : ""));
        if (!exe.isFile()) {
            if (!home.exists() && !home.mkdirs()) throw new IOException("Cannot create " + home);
            File zipFile = new File(home, fileName);
            if (!zipFile.isFile()) {
                System.out.println("Downloading official Gradle distribution: " + distUrl);
                try (InputStream src = new URL(distUrl).openStream()) {
                    Files.copy(src, zipFile.toPath(), StandardCopyOption.REPLACE_EXISTING);
                }
            }
            try (ZipInputStream zin = new ZipInputStream(new FileInputStream(zipFile))) {
                ZipEntry entry;
                while ((entry = zin.getNextEntry()) != null) {
                    File target = new File(home, entry.getName());
                    if (!target.getCanonicalPath().startsWith(home.getCanonicalPath() + File.separator)) {
                        throw new IOException("Unsafe ZIP entry: " + entry.getName());
                    }
                    if (entry.isDirectory()) target.mkdirs();
                    else {
                        File parent = target.getParentFile();
                        if (!parent.exists() && !parent.mkdirs()) throw new IOException("Cannot create " + parent);
                        Files.copy(zin, target.toPath(), StandardCopyOption.REPLACE_EXISTING);
                    }
                    zin.closeEntry();
                }
            }
            if (!exe.isFile()) throw new IOException("Gradle distribution missing " + exe);
            if (!windows) exe.setExecutable(true);
        }
        List<String> command = new ArrayList<String>();
        if (windows) { command.add("cmd"); command.add("/c"); }
        command.add(exe.getAbsolutePath());
        command.addAll(Arrays.asList(args));
        Process p = new ProcessBuilder(command).directory(new File(project)).inheritIO().start();
        System.exit(p.waitFor());
    }
}
