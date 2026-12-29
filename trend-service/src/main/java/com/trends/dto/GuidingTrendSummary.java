package com.trends.dto;

import java.time.OffsetDateTime;
import java.util.List;

public class GuidingTrendSummary {
    private Integer id;
    private String query;
    private List<String> aliases;
    private Integer rankScore;
    private Integer lastHitScore;
    private OffsetDateTime firstSeenAt;
    private OffsetDateTime lastSeenAt;
    private OffsetDateTime retiredAt;
    private Boolean retired;

    public GuidingTrendSummary() {}

    public GuidingTrendSummary(Integer id, String query, List<String> aliases, Integer rankScore, Integer lastHitScore, OffsetDateTime firstSeenAt, OffsetDateTime lastSeenAt, OffsetDateTime retiredAt, Boolean retired) {
        this.id = id;
        this.query = query;
        this.aliases = aliases;
        this.rankScore = rankScore;
        this.lastHitScore = lastHitScore;
        this.firstSeenAt = firstSeenAt;
        this.lastSeenAt = lastSeenAt;
        this.retiredAt = retiredAt;
        this.retired = retired;
    }

    public Integer getId() { return id; }
    public String getQuery() { return query; }
    public List<String> getAliases() { return aliases; }
    public Integer getRankScore() { return rankScore; }
    public Integer getLastHitScore() { return lastHitScore; }
    public OffsetDateTime getFirstSeenAt() { return firstSeenAt; }
    public OffsetDateTime getLastSeenAt() { return lastSeenAt; }
    public OffsetDateTime getRetiredAt() { return retiredAt; }
    public Boolean getRetired() { return retired; }
}
