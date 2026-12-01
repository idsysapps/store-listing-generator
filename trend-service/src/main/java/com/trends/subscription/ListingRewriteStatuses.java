package com.trends.subscription;

import com.fasterxml.jackson.databind.ObjectMapper;
import com.trends.dto.ListingRewriteStatus;
import io.smallrye.mutiny.Multi;

public final class ListingRewriteStatuses {

    public static final String CHANNEL = "listing-rewrite";

    private static final ObjectMapper MAPPER = new ObjectMapper();

    private ListingRewriteStatuses() {}

    public static String statusKey(int briefId) {
        return CHANNEL + ":status:" + briefId;
    }

    /**
     * The status stored before this subscription connected, followed by the live channel.
     * A snapshot for a different brief is ignored.
     */
    public static Multi<ListingRewriteStatus> startingWith(
            ListingRewriteStatus snapshot, int briefId, Multi<ListingRewriteStatus> live) {
        if (!forBrief(snapshot, briefId)) {
            return live;
        }
        return Multi.createFrom().item(snapshot).onCompletion().switchTo(live);
    }

    public static ListingRewriteStatus parse(String json) {
        if (json == null || json.isBlank()) {
            return null;
        }
        try {
            return MAPPER.readValue(json, ListingRewriteStatus.class);
        } catch (Exception ignored) {
            return null;
        }
    }

    public static boolean forBrief(ListingRewriteStatus status, int briefId) {
        return status != null && status.getBriefId() == briefId;
    }

    public static boolean isTerminal(ListingRewriteStatus status) {
        if (status == null || status.getPhase() == null) {
            return false;
        }
        return "done".equals(status.getPhase()) || "failed".equals(status.getPhase());
    }
}
