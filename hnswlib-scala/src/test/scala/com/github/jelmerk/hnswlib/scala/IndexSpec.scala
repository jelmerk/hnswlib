package com.github.jelmerk.hnswlib.scala

import java.io.{ByteArrayInputStream, ByteArrayOutputStream}

import com.github.jelmerk.hnswlib.scala.bruteforce.BruteForceIndex
import com.github.jelmerk.hnswlib.scala.hnsw.HnswIndex
import org.scalatest.funsuite.AnyFunSuite
import org.scalatest.matchers.should.Matchers._

class IndexSpec extends AnyFunSuite {

  private val item = TestItem("1", Array(0.0110f, 0.2341f))

  private def saveAndLoad(index: Index[String, Array[Float], TestItem, Float]): Index[String, Array[Float], TestItem, Float] = {
    index.add(item)
    val baos = new ByteArrayOutputStream
    index.save(baos)
    Index.loadFromInputStream[String, Array[Float], TestItem, Float](new ByteArrayInputStream(baos.toByteArray))
  }

  test("loads a saved hnsw index without knowing its type") {
    val loaded = saveAndLoad(HnswIndex[String, Array[Float], TestItem, Float](2, floatCosineDistance, maxItemCount = 10))

    loaded shouldBe a [HnswIndex[_, _, _, _]]
    loaded.size should be (1)
  }

  test("loads a saved brute force index without knowing its type") {
    val loaded = saveAndLoad(BruteForceIndex[String, Array[Float], TestItem, Float](2, floatCosineDistance))

    loaded shouldBe a [BruteForceIndex[_, _, _, _]]
    loaded.size should be (1)
  }

  test("reports memory used by an hnsw index and its exact view") {
    val index = HnswIndex[String, Array[Float], TestItem, Float](2, floatCosineDistance, maxItemCount = 10)
    index.add(item)

    index.ramBytesUsed should be > 0L
    index.asExactIndex.ramBytesUsed should be (index.ramBytesUsed)
  }

  test("reports memory used by a brute force index") {
    val index = BruteForceIndex[String, Array[Float], TestItem, Float](2, floatCosineDistance)
    index.add(item)

    index.ramBytesUsed should be > 0L
  }
}
