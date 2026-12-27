/*
 * The game's folder in the system's Files app: its saves, settings, log, texture packs and mods, for a player to copy in and
 * out (Android hides an app's own folder from file managers; the system's document pages are the way it offers). Nothing
 * outside that folder is ever given.
 */
package org.ps2port;

import android.content.pm.ApplicationInfo;
import android.database.Cursor;
import android.database.MatrixCursor;
import android.os.CancellationSignal;
import android.os.ParcelFileDescriptor;
import android.provider.DocumentsContract;
import android.provider.DocumentsContract.Document;
import android.provider.DocumentsContract.Root;
import android.provider.DocumentsProvider;
import android.webkit.MimeTypeMap;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;

public class PortFiles extends DocumentsProvider {
    private static final String[] ROOT = {Root.COLUMN_ROOT_ID, Root.COLUMN_DOCUMENT_ID, Root.COLUMN_TITLE, Root.COLUMN_FLAGS,
                                          Root.COLUMN_ICON, Root.COLUMN_AVAILABLE_BYTES};
    private static final String[] DOCUMENT = {Document.COLUMN_DOCUMENT_ID, Document.COLUMN_DISPLAY_NAME, Document.COLUMN_MIME_TYPE,
                                              Document.COLUMN_SIZE, Document.COLUMN_LAST_MODIFIED, Document.COLUMN_FLAGS};

    @Override public boolean onCreate() { return true; }

    private File top() throws FileNotFoundException {
        File dir = getContext().getExternalFilesDir(null);
        if (dir == null) throw new FileNotFoundException("no storage");
        return dir;
    }

    /* A document's name is its path within the folder ("/", "/saves/..."). */
    private File file(String id) throws FileNotFoundException {
        try {
            File top = top().getCanonicalFile(), file = new File(top, id).getCanonicalFile();
            if (!file.equals(top) && !file.getPath().startsWith(top.getPath() + File.separator)) throw new FileNotFoundException(id);
            return file;
        } catch (IOException e) {
            throw new FileNotFoundException(id);
        }
    }
    private String id(File file) throws FileNotFoundException {
        try {
            String rest = file.getCanonicalPath().substring(top().getCanonicalPath().length());
            return rest.isEmpty() ? "/" : rest;
        } catch (IOException e) {
            throw new FileNotFoundException(file.getName());
        }
    }

    private static String type(File file) {
        if (file.isDirectory()) return Document.MIME_TYPE_DIR;
        String name = file.getName();
        int dot = name.lastIndexOf('.');
        String end = dot < 0 ? "" : name.substring(dot + 1).toLowerCase();
        if (end.equals("log") || end.equals("ini") || end.equals("txt")) return "text/plain";
        String known = MimeTypeMap.getSingleton().getMimeTypeFromExtension(end);
        return known != null ? known : "application/octet-stream";
    }

    private void add(MatrixCursor to, File file) throws FileNotFoundException {
        int flags = file.isDirectory() ? Document.FLAG_DIR_SUPPORTS_CREATE : Document.FLAG_SUPPORTS_WRITE;
        if (!file.equals(top())) flags |= Document.FLAG_SUPPORTS_DELETE | Document.FLAG_SUPPORTS_RENAME;
        MatrixCursor.RowBuilder row = to.newRow();
        row.add(Document.COLUMN_DOCUMENT_ID, id(file));
        row.add(Document.COLUMN_DISPLAY_NAME, file.equals(top()) ? label() : file.getName());
        row.add(Document.COLUMN_MIME_TYPE, type(file));
        row.add(Document.COLUMN_SIZE, file.length());
        row.add(Document.COLUMN_LAST_MODIFIED, file.lastModified());
        row.add(Document.COLUMN_FLAGS, flags);
    }

    private String label() {
        ApplicationInfo info = getContext().getApplicationInfo();
        return info.loadLabel(getContext().getPackageManager()).toString();
    }

    @Override public Cursor queryRoots(String[] projection) throws FileNotFoundException {
        MatrixCursor roots = new MatrixCursor(projection != null ? projection : ROOT);
        MatrixCursor.RowBuilder row = roots.newRow();
        row.add(Root.COLUMN_ROOT_ID, "files");
        row.add(Root.COLUMN_DOCUMENT_ID, "/");
        row.add(Root.COLUMN_TITLE, label());
        row.add(Root.COLUMN_FLAGS, Root.FLAG_SUPPORTS_CREATE | Root.FLAG_LOCAL_ONLY | Root.FLAG_SUPPORTS_IS_CHILD);
        row.add(Root.COLUMN_ICON, getContext().getApplicationInfo().icon);
        row.add(Root.COLUMN_AVAILABLE_BYTES, top().getFreeSpace());
        return roots;
    }

    @Override public Cursor queryDocument(String id, String[] projection) throws FileNotFoundException {
        MatrixCursor one = new MatrixCursor(projection != null ? projection : DOCUMENT);
        File file = file(id);
        if (!file.exists()) throw new FileNotFoundException(id);
        add(one, file);
        return one;
    }

    @Override public Cursor queryChildDocuments(String id, String[] projection, String order) throws FileNotFoundException {
        MatrixCursor all = new MatrixCursor(projection != null ? projection : DOCUMENT);
        File[] files = file(id).listFiles();
        if (files != null) for (File f : files) add(all, f);
        all.setNotificationUri(getContext().getContentResolver(), DocumentsContract.buildChildDocumentsUri(authority(), id));
        return all;
    }

    private String authority() { return getContext().getPackageName() + ".files"; }

    private void changed(File folder) throws FileNotFoundException {
        getContext().getContentResolver().notifyChange(DocumentsContract.buildChildDocumentsUri(authority(), id(folder)), null);
    }

    @Override public ParcelFileDescriptor openDocument(String id, String mode, CancellationSignal signal) throws FileNotFoundException {
        return ParcelFileDescriptor.open(file(id), ParcelFileDescriptor.parseMode(mode));
    }

    @Override public boolean isChildDocument(String parent, String id) {
        try {
            return file(id).getPath().startsWith(file(parent).getPath());
        } catch (FileNotFoundException e) {
            return false;
        }
    }

    @Override public String createDocument(String parent, String type, String name) throws FileNotFoundException {
        File file = file(id(file(parent)) + "/" + name.replace('/', '_'));
        try {
            boolean made = Document.MIME_TYPE_DIR.equals(type) ? file.mkdir() : file.createNewFile();
            if (!made) throw new FileNotFoundException(name + " is there already");
        } catch (IOException e) {
            throw new FileNotFoundException(name);
        }
        changed(file.getParentFile());
        return id(file);
    }

    @Override public String renameDocument(String id, String name) throws FileNotFoundException {
        File from = file(id), to = new File(from.getParentFile(), name.replace('/', '_'));
        if (from.equals(top()) || to.exists() || !from.renameTo(to)) throw new FileNotFoundException(name);
        changed(to.getParentFile());
        return id(to);
    }

    @Override public void deleteDocument(String id) throws FileNotFoundException {
        File file = file(id);
        if (file.equals(top())) throw new FileNotFoundException(id);
        delete(file);
        changed(file.getParentFile());
    }
    private static void delete(File file) {
        File[] inside = file.isDirectory() ? file.listFiles() : null;
        if (inside != null) for (File f : inside) delete(f);
        file.delete();
    }
}
