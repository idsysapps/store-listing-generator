package com.trends.subscription;

import com.trends.dto.ListingRewriteStatus;
import io.smallrye.mutiny.Multi;
import org.junit.jupiter.api.Test;

import java.time.Duration;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ListingRewriteStatusesTest {

    @Test
    void parseReadsTheStatusTheWorkerPublishes() {
        String json = "{\"briefId\":7,\"phase\":\"done\","
                + "\"listingDescription\":\"For coffee lovers on Sunday.\",\"error\":null}";

        ListingRewriteStatus status = ListingRewriteStatuses.parse(json);

        assertEquals(7, status.getBriefId());
        assertEquals("done", status.getPhase());
        assertEquals("For coffee lovers on Sunday.", status.getListingDescription());
        assertTrue(ListingRewriteStatuses.forBrief(status, 7));
        assertFalse(ListingRewriteStatuses.forBrief(status, 4));
        assertTrue(ListingRewriteStatuses.isTerminal(status));
    }

    @Test
    void aBrokenPayloadIsSkipped() {
        assertNull(ListingRewriteStatuses.parse("not json"));
        assertNull(ListingRewriteStatuses.parse(""));
        assertFalse(ListingRewriteStatuses.forBrief(null, 7));
    }

    @Test
    void theStatusKeyMatchesTheKeyTheWorkerWrites() {
        assertEquals("listing-rewrite:status:7", ListingRewriteStatuses.statusKey(7));
    }

    @Test
    void theSnapshotIsSentBeforeLiveEvents() {
        ListingRewriteStatus snapshot = status("rewriting");
        ListingRewriteStatus live = status("done");

        List<ListingRewriteStatus> seen = ListingRewriteStatuses
                .startingWith(snapshot, 7, Multi.createFrom().item(live))
                .collect().asList()
                .await().atMost(Duration.ofSeconds(2));

        assertEquals(List.of("rewriting", "done"),
                seen.stream().map(ListingRewriteStatus::getPhase).toList());
    }

    private static ListingRewriteStatus status(String phase) {
        ListingRewriteStatus status = new ListingRewriteStatus();
        status.setBriefId(7);
        status.setPhase(phase);
        return status;
    }
}
