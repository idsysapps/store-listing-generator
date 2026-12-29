package com.trends.domain;

import io.quarkus.hibernate.orm.panache.PanacheEntityBase;
import jakarta.persistence.*;
import java.time.OffsetDateTime;

@Entity
@Table(name = "guiding_trends")
public class GuidingTrend extends PanacheEntityBase {

    @Id
    @GeneratedValue(strategy = GenerationType.IDENTITY)
    public Integer id;

    @Column(name = "query", nullable = false, length = 255)
    public String query;

    @Column(name = "aliases", columnDefinition = "TEXT[]")
    public String[] aliases;

    /** The rank at the last hit. Current heat decays from {@link #lastSeenAt}. */
    @Column(name = "rank_score", nullable = false)
    public Integer rankScore;

    @Column(name = "first_seen_at")
    public OffsetDateTime firstSeenAt;

    @Column(name = "last_seen_at")
    public OffsetDateTime lastSeenAt;

    @Column(name = "retired_at")
    public OffsetDateTime retiredAt;

    public GuidingTrend() {}
}
